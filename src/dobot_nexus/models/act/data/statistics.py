"""ACT checkpoint statistics and explicit codec overrides."""

import numpy as np


def _stat_matches(left, right, field, eps):
    if left is None or right is None:
        return False
    actual, expected = getattr(left, field), getattr(right, field)
    if actual is None or expected is None or actual.shape != expected.shape:
        return False
    if field == "std":
        return np.allclose(actual + eps, expected + eps, rtol=1e-5, atol=0)
    if field == "mean":
        scale = np.maximum(left.std + eps, right.std + eps)
    else:
        if any(q is None for q in (left.q01, left.q99, right.q01, right.q99)):
            return False
        width = np.maximum(left.q99 - left.q01, right.q99 - right.q01)
        scale = np.maximum(width, 0.0) + eps
    return np.all(np.abs(actual - expected) <= 1e-5 * scale)


def check_stats_override(requested, trained, mapping, *, normalization, norm_convention):
    eps = 1e-8 if normalization == "zscore" and norm_convention == "lerobot" else 1e-6
    fields = {"zscore": ("std", "mean"), "quantile": ("q01", "q99")}[normalization]
    for name, key in (
        ("state", mapping.get("state", "observation.state")),
        ("actions", mapping.get("action", "action")),
    ):
        left = requested.get(name, requested.get(key))
        right = trained.get(name, trained.get(key))
        for field in fields:
            if not _stat_matches(left, right, field, eps):
                raise ValueError(
                    f"data.norm_stats_path conflicts with trained {name}.{field}. "
                    "Set model.allow_artifact_codec_override=true for intentional transfer"
                )
