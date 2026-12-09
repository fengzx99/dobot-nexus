# Dobot Nexus Contributor Guide

Algorithm-facing VLA/policy mapping layer with small, stable public contracts. See `docs/nexus_architecture_and_integration_guide.md` and `docs/code_integration_and_change_rules.md` for detailed guides; this file defines the hard engineering boundaries.

## Module Ownership & Boundaries

| Layer | Owns | Must NOT |
| --- | --- | --- |
| `core/`, `training/`, `inference/` | Stable public contracts, `BCTrainer`, Artifact manager, policy/transport runtime | Import concrete models; leak model names, camera layouts, or memory state into `inference/transport/` |
| `data/` | Shared dataset readers, `resize_with_pad`, `NormStats`, generic transforms (`zscore`, `quantile`, integer-safe `delta`) | Absorb model tokenization, augmentation, embodiment routing, or model-specific codecs |
| `models/<model>/` | Self-contained `configuration_<model>.py`, `modeling_<model>.py`, `data_adapter_<model>.py`, operators, acceleration, licenses, `requirements.txt` | Cross-import sibling models under `models/`; import algorithm Trainers or distributed workers |
| `algorithms/<algorithm>/` | Recipes, labeling/losses, multi-optimizer/online RL jobs, replay, distributed execution & recovery | Statically import concrete models under `models/` (resolve via `model.target` or Artifacts) |
| `modules/<component>/` | Reusable model-agnostic components (`value/`, `memory/`, `rtc/`, `serving/`) | Import `algorithms/`, `models/`, dataset readers, or job orchestrators |
| `runtime/` | Execution contracts and backends (`runtime/local/` for CPU tests; `runtime/ray/` for RLinf/Ray) | Leak Ray/RLinf imports outside `runtime/ray/` or place orchestration in `modules/` or `core/` |

- **Single model contract**: Integrate all models (in-repo or external) solely through `BaseVLAModule` and `BaseDataAdapter` in `models/base.py`, selected via `model.target`. Do not add intermediate model-family base classes (`BaseDiffusionModel`, `BaseVLM`, `BaseRLModel`) or a global model registry.
- **Self-contained operators**: Use ordinary Python imports with no import-time compilation. Keep model operator cores (`torch_core/`, Pi0's `vendor/rlinf_core/`) free of RLinf workers, Ray, schedulers, registries, and policy wrappers.
- **Artifacts & deployment**: Training and inference must share `model.target` and the Artifact manifest. Save Torch deployment weights and model-owned assets directly from trained parameters without requiring a base checkpoint at save time. Pi0.5 production training/deployment is Torch-only; keep numerical profile IDs and Artifact metadata independent of optional reference engines.
- **Lazy dependencies**: Keep `__init__.py` lightweight; import heavy or optional dependencies lazily with actionable `ImportError` messages.
- **Rule of Two**: Extract new shared abstractions into `core/`, `modules/`, or `runtime/` only after at least two distinct models or algorithms converge on identical, model-agnostic semantics.
- **Debug/reference isolation**: Keep optional reference engines, converters, benchmarks, and live GPU/cluster diagnostics in Git-ignored `local_script/`; never import `local_script/` from `src/` or `tests/`.

## RL Extensions

- Extend RL via optional capability methods on `BaseVLAModule` / `BaseDataAdapter` (raising `NotImplementedError` by default) paired with typed contracts in `core/rl_contracts.py`.
- Model-side algorithm adapters (`models/<model>/<algorithm>/` or `*_recap.py`) may call algorithm math/data helpers, never algorithm Trainers or distributed workers.
- Keep `BCTrainer` scoped to single-model supervised / offline-reweighted training (BC, RECAP ACP). Route multi-optimizer or online-rollout RL through `algorithm.target` with `(config, experiment) -> TrainResult`.
- Load RLinf/Ray only via `runtime.factory.create_runtime()` inside `Trainer.run()`, keeping Env/Rollout/Replay/Learner logic plain Python/Torch so CPU tests run without cluster dependencies.
- Keep multi-optimizer/Replay recovery checkpoints algorithm-owned and separate from deployment; export deployable RL policies as standard v2 Artifacts implementing `BaseVLAModule` (excluding critics and Replay).

## PR Splitting & Review Scope

- **Split PRs by layer**: Put shared data-layer or infrastructure changes (`data/`, `core/`, `training/`, `inference/`, `runtime/`, `modules/`) in a dedicated PR/branch. Never mix shared infrastructure modifications with a new model integration on the same branch/PR.
- **Bound adversarial & code review scope**: Restrict review fixes and regression tests to **P0/P1** issues affecting training/inference correctness, public contract compatibility, or data integrity. Do not add security-audit-grade filesystem hardening (e.g., TOCTOU `O_NOFOLLOW`/`dir_fd` choreography, multi-hop symlink defenses, or bloated edge-case test matrices) to local single-host training scaffolds.

## Documentation & Checks

- Write for first-time readers: document current capabilities, active configs, dependencies, source attributions/licenses, and runnable commands. Leave removed code and migration history in Git.
- Required CPU checks before handoff:
  ```bash
  PYTHONPATH=src:. python -m unittest discover -s tests -v
  python -m compileall -q src tests
  ```
- Place tests in `tests/models/<model>/`, `tests/algorithms/<algorithm>/`, and `tests/modules/<component>/`. Add CPU contract tests for every stable-contract change (optional capability failures, dependency isolation, Artifact round-trips, Role protocols). Keep `tests/` free of `local_script/` and live-cluster dependencies.

## Git Commits

- Keep each commit focused on one independently reviewable purpose with its directly related tests, configs, and docs. Split mixed files by hunk, order commits by dependency, and group large multi-part changes cleanly by responsibility.
- Follow English Conventional Commits: `<type>(<scope>): <imperative summary>` (specific submodule scope, `<=72` chars; e.g., `perf(memory): reuse history projections across denoising steps`).
- Inspect staged diffs before every commit and stage explicit paths/hunks. Preserve unrelated user changes; never commit ignored outputs, weights, benchmarks, reports, or credentials.
- Report only checks actually run, distinguish per-commit from final-tree checks, and never imply that CPU tests validate GPU performance or numerical parity.
