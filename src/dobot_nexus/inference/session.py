from __future__ import annotations

import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass, fields, is_dataclass
from numbers import Integral, Real
from threading import RLock
from typing import Any

import numpy as np

from dobot_nexus.core.contracts import ObservationBatch, RTCGuidanceOptions, SamplingOptions
from dobot_nexus.modules.rtc import (
    ActionChunkQueue,
    InferRTCConfig,
    LatencyTracker,
    slice_valid_action_prefix,
)


def _clone_value(value: Any) -> Any:
    if value is None or isinstance(value, bool | int | float | str | bytes):
        return value
    if isinstance(value, np.ndarray):
        return np.array(value, order="C", copy=True)
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clone_value(v) for v in value]
    if isinstance(value, tuple):
        if hasattr(value, "_fields"):
            return type(value)(*(_clone_value(v) for v in value))
        return tuple(_clone_value(v) for v in value)
    if is_dataclass(value) and not isinstance(value, type):
        cloned = object.__new__(type(value))
        for f in fields(value):
            object.__setattr__(cloned, f.name, _clone_value(getattr(value, f.name)))
        return cloned
    return value


def _clone_observation(observation: ObservationBatch) -> ObservationBatch:
    """Deep-copy an ObservationBatch preserving concrete subclasses (e.g. Memory)."""
    return _clone_value(observation)


def _temporal_coefficient(value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError("temporal_ensemble_coeff must be a finite real number.")
    return float(value)


class TemporalEnsembler:
    """Average overlapping action predictions online, indexing weights from oldest to newest."""

    def __init__(self, coeff: float, chunk_size: int) -> None:
        coeff = _temporal_coefficient(coeff)
        if isinstance(chunk_size, bool) or not isinstance(chunk_size, Integral) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer.")
        self.chunk_size = int(chunk_size)
        offsets = np.arange(self.chunk_size)
        self._max_prior = offsets[::-1]
        # Scale each weighted sum by its largest weight. For negative coefficients
        # the newest weight is 1 and all prior contributions decay on each update.
        with np.errstate(over="ignore", under="ignore"):
            weights = np.exp(-abs(coeff) * offsets.astype(np.float64))
        self._weight_sums = weights.cumsum()
        self._new_weights = weights if coeff >= 0 else np.ones_like(weights)
        self._history_decay = math.exp(min(coeff, 0.0))
        self.reset()

    def reset(self) -> None:
        self._pending: np.ndarray | None = None
        self._prior_chunks = 0

    def update(self, chunk: np.ndarray) -> np.ndarray:
        """Consume a [B,H,D] chunk and return the current [B,D] action."""
        sums = np.array(chunk, dtype=np.float64, copy=True)
        if sums.ndim != 3 or sums.shape[1] != self.chunk_size or not all(sums.shape):
            raise ValueError(f"Expected nonempty action chunk with shape [B,{self.chunk_size},D].")
        if self._pending is not None:
            if sums[:, :-1].shape != self._pending.shape:
                raise ValueError("Reset temporal ensembling before changing batch or action size.")
            # Later steps in the chunk have fewer overlapping predictions.
            prior = np.minimum(self._prior_chunks, self._max_prior)
            sums *= self._new_weights[prior, None]
            sums[:, :-1] += self._history_decay * self._pending
        action = sums[:, 0] / self._weight_sums[self._prior_chunks]
        self._pending = sums[:, 1:]
        self._prior_chunks = min(self._prior_chunks + 1, self.chunk_size - 1)
        return action.astype(np.float32)


@dataclass(frozen=True)
class SessionOptions:
    execute_steps: int
    seed: int | None = None
    num_steps: int | None = None
    rtc: InferRTCConfig | None = None
    temporal_ensemble_coeff: float | None = None

    def __post_init__(self) -> None:
        if self.temporal_ensemble_coeff is not None:
            coeff = _temporal_coefficient(self.temporal_ensemble_coeff)
            object.__setattr__(self, "temporal_ensemble_coeff", coeff)
        if self.rtc is not None and not isinstance(self.rtc, InferRTCConfig):
            if isinstance(self.rtc, dict):
                object.__setattr__(self, "rtc", InferRTCConfig.from_mapping(self.rtc))
            else:
                raise TypeError(
                    f"SessionOptions.rtc must be InferRTCConfig or dict, got {type(self.rtc)!r}."
                )


class _SessionState:
    def __init__(self, policy, options: SessionOptions, rtc: InferRTCConfig | None) -> None:
        if options.temporal_ensemble_coeff is not None:
            if rtc is not None and rtc.enabled:
                raise ValueError("Temporal ensembling and RTC are mutually exclusive.")
            if options.execute_steps != 1:
                raise ValueError("Temporal ensembling requires execute_steps=1.")
        validate = getattr(policy, "validate_session_options", None)
        if validate is not None:
            validate(options)
        if options.execute_steps <= 0:
            raise ValueError("SessionOptions.execute_steps must be positive.")
        if options.execute_steps > policy.spec.action_horizon:
            raise ValueError(
                "execute_steps cannot exceed the policy action horizon: "
                f"{options.execute_steps} > {policy.spec.action_horizon}."
            )
        if rtc is not None:
            rtc.validate_horizon(policy.spec.action_horizon)
        self.policy = policy
        self.options = options
        self._identity = None
        self._batch_size: int | None = None
        self._seed = options.seed
        self._lock = RLock()

    def act_with_remaining(self, observation: ObservationBatch | dict) -> tuple[np.ndarray, int]:
        with self._lock:
            return self.act(observation), self.remaining_steps

    def _validate_observation(self, observation: ObservationBatch | dict) -> ObservationBatch:
        canonical = ObservationBatch.from_value(observation)
        identity = (tuple(canonical.env_ids or []), tuple(canonical.prompt))
        if self._identity is not None and identity != self._identity:
            raise ValueError(
                f"{type(self).__name__} env_ids or prompt changed; reset before changing tasks."
            )
        self._identity = identity
        if self._batch_size is not None and canonical.batch_size != self._batch_size:
            raise ValueError(
                f"{type(self).__name__} batch size changed without reset: "
                f"{canonical.batch_size} != {self._batch_size}."
            )
        return canonical


class PolicySession(_SessionState):
    """Synchronous robot control with buffered chunks or per-step temporal ensembling."""

    def __init__(self, policy, options: SessionOptions) -> None:
        super().__init__(policy, options, options.rtc)
        self._buffer: np.ndarray | None = None
        self._valid_prefix: np.ndarray | None = None
        self._cursor = 0
        self._ensembler = (
            TemporalEnsembler(options.temporal_ensemble_coeff, policy.spec.action_horizon)
            if options.temporal_ensemble_coeff is not None else None
        )

    def __copy__(self):
        # MemorySession stages a shallow copy before acting. Both sessions can
        # share past chunk arrays because ensemble updates allocate fresh sums.
        staged = type(self).__new__(type(self))
        staged.__dict__ = vars(self).copy()
        staged._ensembler = copy(self._ensembler)
        return staged

    @property
    def empty(self) -> bool:
        return self._buffer is None or self._cursor >= self._buffer.shape[1]

    @property
    def remaining_steps(self) -> int:
        return 0 if self.empty else int(self._buffer.shape[1] - self._cursor)

    def reset(self, seed: int | None = None) -> None:
        with self._lock:
            self._reset(seed)

    def _reset(self, seed=None):
        self._identity = None
        self._buffer = None
        self._valid_prefix = None
        self._cursor = 0
        self._batch_size = None
        if self._ensembler is not None:
            self._ensembler.reset()
        if seed is not None:
            self._seed = int(seed)

    def close(self) -> None:
        self.reset()

    def _build_rtc_options(self) -> RTCGuidanceOptions | None:
        rtc = self.options.rtc
        if rtc is None or not rtc.enabled or self._valid_prefix is None:
            return None
        leftover = self._valid_prefix[:, self._cursor :]
        if leftover.shape[1] == 0:
            return None
        delay = int(rtc.inference_delay or 0)
        delay = min(delay, int(leftover.shape[1]), int(self.policy.spec.action_horizon) - 1)
        return RTCGuidanceOptions(
            mode=rtc.mode,
            prefix_actions=leftover,
            inference_delay=max(0, delay),
            execution_horizon=rtc.execution_horizon,
            prefix_schedule=rtc.prefix_schedule,
            max_guidance_weight=rtc.max_guidance_weight,
        )

    def act(self, observation: ObservationBatch | dict) -> np.ndarray:
        with self._lock:
            return self._act(observation)

    def _act(self, observation):
        canonical = self._validate_observation(observation)
        if self.empty:
            sampling = SamplingOptions(
                seed=self._seed, num_steps=self.options.num_steps, rtc=self._build_rtc_options()
            )
            output = self.policy.predict_chunk(canonical, sampling)
            full = np.asarray(output.actions, dtype=np.float32)
            valid_prefix = slice_valid_action_prefix(full, output.valid_mask)
            if self._ensembler is not None:
                if valid_prefix.shape[1] != self.policy.spec.action_horizon:
                    raise ValueError(
                        "Temporal ensembling requires a full valid action horizon "
                        f"of {self.policy.spec.action_horizon} steps, got {valid_prefix.shape[1]}."
                    )
                action = self._ensembler.update(valid_prefix)
                self._batch_size = canonical.batch_size
                return action
            if valid_prefix.shape[1] == 0:
                raise ValueError(
                    "Policy returned zero valid action steps (invalid action at step 0)."
                )
            # A policy may reuse its output storage on its very next prediction.
            # Staged sessions can safely share this immutable, session-owned chunk.
            self._valid_prefix = np.array(valid_prefix, dtype=np.float32, order="C", copy=True)
            self._valid_prefix.setflags(write=False)
            self._buffer = self._valid_prefix[:, : self.options.execute_steps]
            self._cursor = 0
            self._batch_size = canonical.batch_size
        assert self._buffer is not None
        action = self._buffer[:, self._cursor]
        self._cursor += 1
        return np.array(action, dtype=np.float32, order="C", copy=True)


@dataclass
class _PendingPrediction:
    future: Future[tuple[Any, float]]
    cursor_at_submit: int
    generation_at_submit: int
    estimated_delay: int


class AsyncPolicySession(_SessionState):
    """Real-Time Chunking (RTC) asynchronous session with background overlapped chunking."""

    def __init__(self, policy, options: SessionOptions) -> None:
        if options.temporal_ensemble_coeff is not None:
            raise ValueError(
                "Temporal ensembling requires a synchronous PolicySession with RTC disabled."
            )
        if not getattr(policy, "supports_rtc", True):
            raise ValueError("Policy does not support RTC async execution.")
        self.rtc_config = options.rtc or InferRTCConfig(enabled=True, async_execution=True)
        super().__init__(policy, options, self.rtc_config)
        self._queue = ActionChunkQueue()
        self._latency = LatencyTracker()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="nexus-rtc")
        self._pending: _PendingPrediction | None = None
        self._chunk_counter = 0
        self._merge_count = 0
        self._sync_fallback_count = 0
        self._closed = False

    def __enter__(self) -> AsyncPolicySession:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    @property
    def empty(self) -> bool:
        return self._queue.empty

    @property
    def remaining_steps(self) -> int:
        return self._queue.remaining_steps

    @property
    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "chunks_predicted": self._chunk_counter,
                "async_merges": self._merge_count,
                "sync_fallbacks": self._sync_fallback_count,
                "remaining_steps": self._queue.remaining_steps,
                "pending": self._pending is not None,
                "p95_latency_ms": self._latency.p95() * 1000.0,
                "max_latency_ms": self._latency.max() * 1000.0,
            }

    def _prefetch_remaining_threshold(self) -> int:
        if self.rtc_config.prefetch_threshold is not None:
            return self.rtc_config.prefetch_threshold
        return max(1, int(self.policy.spec.action_horizon) - int(self.options.execute_steps))

    def _next_seed(self) -> int | None:
        index = self._chunk_counter
        self._chunk_counter += 1
        if self._seed is None:
            return None
        return self._seed + index

    def _estimate_delay(self, leftover_len: int) -> int:
        if leftover_len <= 0:
            return 0
        horizon_cap = min(
            leftover_len,
            int(self.policy.spec.action_horizon) - 1,
            *(
                [self.rtc_config.max_delay_steps]
                if self.rtc_config.max_delay_steps is not None
                else []
            ),
        )
        if horizon_cap <= 0:
            return 0
        if self.rtc_config.inference_delay is not None:
            return min(int(self.rtc_config.inference_delay), horizon_cap)
        estimated = self._latency.estimate_delay_steps(
            self.rtc_config.control_hz,
            percentile=self.rtc_config.delay_percentile,
            margin_steps=self.rtc_config.delay_margin_steps,
            default_delay=min(2, horizon_cap),
            max_delay=horizon_cap,
        )
        # Prefetch snapshots leftover before dequeueing the current tick's action,
        # so at least 1 step is committed before the background prediction merges.
        return max(1, min(estimated, horizon_cap))

    def _run_prediction(
        self, observation: ObservationBatch, options: SamplingOptions
    ) -> tuple[Any, float]:
        started = time.perf_counter()
        output = self.policy.predict_chunk(observation, options)
        elapsed = time.perf_counter() - started
        return output, elapsed

    def _harvest_if_ready(self, *, wait: bool = False) -> bool:
        pending = self._pending
        if pending is None:
            return False
        if not wait and not pending.future.done():
            return False
        self._pending = None
        output, elapsed = pending.future.result()
        self._latency.add(elapsed)
        merged, _ = self._queue.merge_async(
            output.actions,
            cursor_at_submit=pending.cursor_at_submit,
            generation_at_submit=pending.generation_at_submit,
            valid_mask=output.valid_mask,
        )
        if merged:
            self._merge_count += 1
        return merged

    def _submit_prefetch(self, canonical: ObservationBatch) -> None:
        leftover, cursor_at_submit, gen_at_submit = self._queue.snapshot_leftover()
        if leftover is None or leftover.shape[1] == 0:
            return
        est_delay = self._estimate_delay(int(leftover.shape[1]))
        rtc_opts = (
            RTCGuidanceOptions(
                mode=self.rtc_config.mode,
                prefix_actions=leftover,
                inference_delay=est_delay,
                execution_horizon=self.rtc_config.execution_horizon,
                prefix_schedule=self.rtc_config.prefix_schedule,
                max_guidance_weight=self.rtc_config.max_guidance_weight,
            )
            if self.rtc_config.enabled
            else None
        )
        sampling = SamplingOptions(
            seed=self._next_seed(),
            num_steps=self.options.num_steps,
            rtc=rtc_opts,
        )
        obs_snapshot = _clone_observation(canonical)
        future = self._executor.submit(self._run_prediction, obs_snapshot, sampling)
        self._pending = _PendingPrediction(
            future=future,
            cursor_at_submit=cursor_at_submit,
            generation_at_submit=gen_at_submit,
            estimated_delay=est_delay,
        )

    def reset(self, seed: int | None = None) -> None:
        with self._lock:
            pending = self._pending
            self._pending = None
            self._queue.reset()
            self._latency.reset()
            self._identity = None
            self._batch_size = None
            self._chunk_counter = 0
            if seed is not None:
                self._seed = int(seed)
        if pending is not None:
            pending.future.cancel()
            try:
                pending.future.result()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self.reset()
        self._executor.shutdown(wait=True, cancel_futures=True)

    def act(self, observation: ObservationBatch | dict) -> np.ndarray:
        with self._lock:
            if self._closed:
                raise RuntimeError("AsyncPolicySession is closed.")
            canonical = self._validate_observation(observation)
            self._batch_size = canonical.batch_size

            # 1. Harvest completed background chunk immediately without blocking.
            self._harvest_if_ready(wait=False)

            # 2. Cold start or completely drained queue: block if pending, else run sync chunk.
            if self._queue.empty:
                if self._pending is not None:
                    self._harvest_if_ready(wait=True)
                if self._queue.empty:
                    is_fallback = (
                        self._chunk_counter > 0 and int(self.policy.spec.action_horizon) > 1
                    )
                    output, elapsed = self._run_prediction(
                        canonical,
                        SamplingOptions(
                            seed=self._next_seed(),
                            num_steps=self.options.num_steps,
                        ),
                    )
                    if is_fallback:
                        self._sync_fallback_count += 1
                    self._latency.add(elapsed)
                    self._queue.replace(
                        output.actions,
                        delay_steps=0,
                        valid_mask=output.valid_mask,
                    )

            # 3. Snapshot observation, committed prefix, and cursor BEFORE dequeueing the
            # current tick's action so step 0 of the prefetched chunk aligns with `canonical`.
            if (
                self._pending is None
                and int(self.policy.spec.action_horizon) > 1
                and (self._queue.remaining_steps - 1) <= self._prefetch_remaining_threshold()
            ):
                self._submit_prefetch(canonical)

            action = self._queue.get()
            if action is None:
                raise RuntimeError("AsyncPolicySession queue unexpectedly returned None.")

            return action
