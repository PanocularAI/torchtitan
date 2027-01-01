# FORK-DELTA — PanocularAI/torchtitan

What this fork adds on top of upstream `pytorch/torchtitan`, why, and what an upstream sync
has to watch.

Measured against upstream `32010338b` (2026-12-07): **11 modified upstream files, +533 / −40**,
plus one new module, 7 new test files and this one. On the previous base `a182e530` the delta was 13 modified
files.

## The cost model

A rebase conflicts only on files **both sides touched**. Added files never conflict, so new
tests are free. The carrying cost is the modified upstream files, and keeping that list short
is what keeps upstream syncs cheap.

## Modified — the conflict surface

| File | Δ | What we changed |
|---|---|---|
| `torchtitan/experiments/torchft/manager.py` | +135 / −1 | FT manager wiring for the decentralized strategies: the `heloco` parameter-server strategy (imports `panoengine.decentralized` lazily), `rank0_synchronization_only`, PG checkpoint transport, lighthouse hostname, `copy_pseudogradients_to_cpu`, `max_retries` (commits that may fail in a row before the manager raises). These fields are passed to the PanocularAI/torchft `Manager`. |
| `torchtitan/experiments/torchft/checkpoint.py` | +265 / −2 | With `rank0_synchronization_only`, the in-memory state TorchFT moves between replicas is unsharded: export gathers each DTensor, and load slices each rank's shard from its live layout. Replicas of different sharding degrees (heterogeneous islands) can then heal each other. **DiLoCo's outer state in full checkpoints** (`DiLoCoOuterState`, key `diloco`): per fragment, the outer momentum and `original_parameters`, keyed by parameter name and sharded like the parameters, plus torchft's step (syncs committed), so a resumed replica outranks a fresh one at their first quorum instead of tying at 0, where torchft picks the replica to heal from by id; `track_outer_state` adds it once DiLoCo is built and loads it from the checkpoint the trainer resumed from; a checkpoint without it (or without the step), or with one split into other fragments, loads with a warning and the momentum starts over (a split one still gives torchft's step). Reading a save's outer state picks dcp.load's reader (fsspec for a URL), and `exclude_from_loading` may name `diloco`. **A full save refreshes the FT optimizer's cached state dict** first: its scalars (each group's lr) were those of the last heal, so a resume took its first step at a stale lr. |
| `torchtitan/training_engine.py` | +4 / −1 | `optim_step` counts on from the step `optim.step` leaves instead of writing back the one it started with. A TorchFT replica that heals from a peer loads the peer's train state inside `optim.step`; before, a replaced island healed the weights but restarted its count at 1, so it re-read data, re-warmed the lr, and outlived its peers (or hung on quorum). |
| `torchtitan/experiments/torchft/trainer.py` | +19 / −1 | Passes `pp_enabled` so `heloco` can refuse pipeline parallelism. Hands the DiLoCo object to the checkpointer (`track_outer_state`). |
| `torchtitan/experiments/torchft/tests/test_torchft_checkpoint.py` | +15 / −0 | A full save writes the lr in effect. |
| `torchtitan/rl/controller/controller.py` | +44 / −33 | `_start_rollout_producers` / `_stop_rollout_producers`, factored out of `run()`, so the engine's windowed decentralized RL loop can drive the consume side. `run()` calls the same helper. |
| `torchtitan/rl/controller/work_buffer.py` | +19 / −1 | `pause()` / `resume()`, so rollouts never straddle an outer weight merge. |
| `torchtitan/experiments/transformers_modeling_backend/state_dict_adapter.py` | +19 / −0 | Takes the tie flag from the checkpoint's `config.json`, so a tied checkpoint loads into the untied model the engine builds for every HF-backend preset. Upstream's `init_states()` re-ties after `parallelize`, and FSDP can't shard one weight into two groups. |
| `torchtitan/models/common/attn_gym.py` | +9 / −0 | `require_attn_gym` skips meta-device builds, so a CPU-only process with no triton can describe Qwen3.5 and other linear-attention models. A build on a real device still fails at build. A trainer builds on meta and then materializes, so a training run without the backend now fails at the first forward instead, with the same error. |
| `torchtitan/observability/metrics.py` (+ `tests/unit_tests/cpu/observability/test_mlflow_logger.py`) | +21 / −1 (+19 / −2) | `MLFlowLogger` names the run it starts from `MLFLOW_RUN_NAME` and tags it from `MLFLOW_RUN_TAGS` (`key=value,...`), as `WandBLogger` does with `WANDB_RUN_NAME` and `WANDB_RUN_TAGS`. MLflow itself reads neither, so a launcher that starts many runs could not tell them apart. |

## Added — never conflicts

| File | Covers |
|---|---|
| `torchtitan/experiments/torchft/tests/test_diloco_outer_state.py` | DiLoCo's outer momentum and `original_parameters` survive a save and a cold restart, with one fragment and with two built by `module_split`; a reference loaded into a copy (FSDP's GPU placement of the CPU backup) still reaches the fragment; a save before the first outer step loads; torchft's step survives too; a resumed trainer restores them, and a checkpoint without them (or without the step), or split into other fragments, warns and starts the momentum over (a split one keeps the step); a URL folder is read through fsspec; excluding `diloco` loads the rest. |
| `torchtitan/experiments/torchft/tests/test_healed_step.py` | A replica that heals inside the optimizer step counts on from the peer's step. |
| `torchtitan/experiments/torchft/tests/test_torchft_rank0_sync.py` | Healing between a 2-way-sharded and an unsharded replica, both directions, on a 2-rank gloo mesh with uneven shards. |
| `tests/rl/unit_tests/cpu/test_work_buffer_pause.py` | `pause()` blocks admission, `resume()` and `close()` wake it. |
| `torchtitan/experiments/transformers_modeling_backend/tests/test_tied_checkpoint.py` | The checkpoint's tie flag wins over the model config's. |
| `tests/unit_tests/cpu/models/common/test_attn_gym_meta_build.py` | Meta builds skip the backend check; real builds don't. |
| `torchtitan/components/data/token_files.py` (+ `tests/unit_tests/cpu/components/data/test_token_files.py`) | `TokenFileDataLoader`: pretokenized uint32 token files read at a position that follows the step (seed, step, island slice, DP rank), with no saved data cursor. Resumes after a change of GPUs per island and gives islands of different sizes disjoint samples. The trainer must call `seek()` before each step (the engine does). The tests check parity with packed raw text. |

## The engine owns the decentralized primitives

`experiments/torchft/manager.py` imports `panoengine.decentralized.async_diloco` only inside the
`heloco` branch, so nothing here imports the engine at module-init time. The algorithms, the
parameter server, the RL presets and the decentralized RL coordinator all live in
panofabric-engine. `torchtitan/rl` itself stays here, and the engine imports it from this fork.

## Rebased onto upstream `32010338b` (2026-12-07)

752 upstream commits on top of `a182e530`. Four of our patches became obsolete, one moved
to the engine, one was replaced, one was rebuilt, and the RL patches followed upstream's file
moves:

- **Dropped: `_import_registry`** (`config/manager.py` + its test). #4908 replaced the Tyro
  CLI and `ConfigManager` with `config/loader.py:ConfigLoader`. Its `_load_config` re-raises an
  `ImportError` unless the missing module is the requested one, the same discriminator we
  carried.
- **Dropped: the HF-backend RoPE `inv_freq` fix** (`model.py` + `tests/test_rope_init.py`).
  #5214 fixed the same bug upstream by delegating rotary init to HF's own `_init_weights`, with
  its own `test_rope_init.py`.
- **Dropped: the `torch.distributed.set_timeout` shim** (`distributed/utils.py`). It covered
  torch nightlies around 2.13 that had only the private spelling.
- **Dropped: `default_ft_adamw`** (`torchft/optimizer.py`). Nothing calls it; the engine builds
  its FT-aware AdamW container itself.
- **Moved to the engine: `StdoutJsonLogger`** (`observability/metrics.py`). Upstream replaced
  the `enable_tensorboard`/`enable_wandb` flags with `MetricsProcessor.Config.loggers`, a list of
  `BaseLogger.Config`s that both the pretraining and the RL metrics processors build. An empty
  list now means "export nothing" by design, so the engine adds its own logger to that list
  instead of this fork falling back to it.
- **Replaced: the Qwen3.5 GDN stub** (`models/qwen3_5/gdn.py`, moved by #5184). #5231's
  `models/common/attn_gym.py` makes these models importable without a backend, which covers
  the old stub. But #5231 also fails a missing backend at *build*, so the meta-device skip in
  `require_attn_gym` replaces it. Trainers build on meta too, so without the backend a training
  run now fails at the first forward instead of at build.
- **Rebuilt: rank-0 healing** (`torchft/checkpoint.py`). The old patch monkeypatched
  `ModelWrapper` and `TorchFTOptimizersContainer` at class level. Upstream changes had broken
  it: `ModelWrapper.state_dict()` now `copy_()`s `_get_state_dict()` into a cache of sharded
  parameters; the patch wrote `cache_state_dict` while the field is `cached_state_dict`; #6058
  added `state_dict_key_filter` views; and one optimizer per (model part, pattern) plus #4598's
  flat-key refresh no longer matched its nested, positionally-zipped optimizer dict. The new code
  works only at the TorchFT state-dict closure and keeps upstream's state formats. DCP
  checkpoints are no longer forced unsharded; DCP reshards them on load.
- **Followed:** `rl/controller.py` → `rl/controller/controller.py` and
  `rl/components/work_buffer.py` → `rl/controller/work_buffer.py` (#5316). The producer
  helper now passes upstream's `release_session_fn`.

**New or changed dependencies** since `a182e530`: `spmd_types==0.3.1`,
`attn-gym[linear]==0.0.21`, `renderers==0.2.0`, `httpx==0.28.1`, `datasets>=5.2.0`,
`pyarrow<26`, `torch_checkpointing` (git) and `torch_remat` (git, new pin). Tyro is gone. RL
pins vLLM 0.34.0 on a CUDA 13 torch nightly (`scripts/install_rl_env.sh`, `cu132` by default)
and `torchmonarch>=0.8.0`.

## Upstreaming candidates

| Patch | Note |
|---|---|
| HF backend: tie flag from the checkpoint's `config.json` | Small, self-contained, with a test. Fixes loading a tied checkpoint into an untied model. |
| `require_attn_gym` skips meta builds | Lets CPU-only tooling (cost models, config validation) build linear-attention models on meta. |
| RL `pause()`/`resume()` and the producer helpers | Useful to anyone driving the consume side themselves; small. |
| MLflow run name and tags from the env | Mirrors the W&B logger's env; small, with tests. |

## Consumers

This fork is pinned by SHA, never by branch, from
[panofabric-engine](https://github.com/PanocularAI/panofabric-engine)'s `[train]` extra and
`Makefile`. A moving ref in a published dist is not reproducible, and it breaks outright when
the branch is deleted.
