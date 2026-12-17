# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""FT-aware CheckpointManager subclass.

Adds TorchFT fault tolerance support on top of the base CheckpointManager:
- Per-replica dataloader checkpointing (``_ft_save`` / ``_ft_load``)
- ``participating_rank`` guards so only one replica saves the full checkpoint
- ``ft_manager.set_state_dict_fns`` for in-memory state transfer between replicas
- DiLoCo's outer state in full checkpoints (``DiLoCoOuterState``, PanocularAI fork)
"""

from __future__ import annotations

import logging

import time
from concurrent.futures import Future
from dataclasses import dataclass
from typing import Any, cast

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.nn as nn
from torch.distributed.tensor import distribute_tensor, DTensor

from torchtitan.components.checkpointer import (
    AsyncMode,
    CheckpointManager,
    DATALOADER,
    EMA,
    LR_SCHEDULER,
    MODEL,
    OPTIMIZER,
    TRAIN_STATE,
)
from torchtitan.components.optim import (  # noqa: N811
    EMA as EMAContainer,
    LRSchedulersContainer,
    OptimizersContainer,
)
from torchtitan.experiments.torchft.manager import TorchFTManager
from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer
from torchtitan.models.base.state_dict_adapter import BaseStateDictAdapter
from torchtitan.tools import filesystem
from torchtitan.tools.garbage_collector import GarbageCollector


logger = logging.getLogger(__name__)


def _unshard(state: Any) -> Any:
    """``state`` with every DTensor gathered into a full tensor.

    A collective: every rank of the replica calls it, in the same key order.
    """
    if isinstance(state, DTensor):
        return state.full_tensor()
    if isinstance(state, dict):
        return {k: _unshard(v) for k, v in state.items()}
    return state


def _reshard_like(state: Any, live: Any) -> Any:
    """``state`` with each full tensor sliced to the layout of its DTensor in ``live``.

    Every rank holds the whole ``state`` (rank 0 broadcasts it), so each takes
    its own shard locally and no rank communicates.
    """
    if isinstance(live, DTensor) and isinstance(state, torch.Tensor):
        if isinstance(state, DTensor):
            return state
        return distribute_tensor(
            state.to(live.device),
            live.device_mesh,
            live.placements,
            src_data_rank=None,
        )
    if isinstance(state, dict) and isinstance(live, dict):
        return {
            k: _reshard_like(v, live[k]) if k in live else v for k, v in state.items()
        }
    return state


OUTER = "diloco"


class DiLoCoOuterState:
    """DiLoCo's outer state, kept in full checkpoints (PanocularAI fork, FORK-DELTA.md).

    Per fragment: the outer optimizer's momentum (SGD keeps nothing else; its
    hyperparameters come from the config) and ``original_parameters``, the global
    weights the next pseudo-gradient is measured from. torchft sends both to a
    healing replica but never writes them to disk, so a cold restart used to rebuild
    them: fresh momentum, and the loaded weights as the reference. Both are keyed by
    parameter name and saved sharded like the parameters, so a replica of another
    layout loads them. (By name, not through ``get_optimizer_state_dict``: a fragment
    built by ``module_split`` holds modules under dotted names like ``layers.0``,
    which its FQN lookup can't walk.)

    Also torchft's step (syncs committed): at a first quorum the replicas at the
    highest step are the ones the others heal from, and at step 0 torchft picks one by
    replica id. A resumed replica that kept step 0 could be healed from a fresh one
    beside it, and lose the state it loaded.
    """

    def __init__(self, diloco: Any) -> None:
        self._fragments = diloco._fragments
        self._manager = diloco._manager
        # A fresh SGD has no momentum until its first step. A zero buffer steps exactly
        # as a missing one does, and gives a save made before then the keys a load
        # expects, and a load a tensor to fill.
        for f in self._fragments:
            for _, p in _trained(f):
                state = f._outer_optimizer.state[p]
                if state.get("momentum_buffer") is None:
                    state["momentum_buffer"] = torch.zeros_like(p.detach())

    def state_dict(self) -> dict[str, Any]:
        state: dict[str, Any] = {
            f"fragment_{i}": {
                "momentum": {
                    name: f._outer_optimizer.state[p]["momentum_buffer"]
                    for name, p in _trained(f)
                },
                "original_parameters": {
                    name: _placed_like(f.original_parameters[name], p)
                    for name, p in f._model_fragment.named_parameters()
                },
            }
            for i, f in enumerate(self._fragments)
        }
        state["manager"] = {
            k: torch.tensor(v) for k, v in self._manager.state_dict().items()
        }
        return state

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        # DCP has loaded in place into the tensors ``state_dict`` handed it. Those are
        # the momentum buffers themselves, but under FSDP a reference weight is a copy:
        # torchft keeps it on the CPU, and ``DTensor.from_local`` moves it to the
        # mesh's GPU. Copy the references back.
        for i, f in enumerate(self._fragments):
            for name, t in state_dict[f"fragment_{i}"]["original_parameters"].items():
                local = t.to_local() if isinstance(t, DTensor) else t
                f.original_parameters[name].copy_(local)
        self._manager.load_state_dict(
            {k: int(v) for k, v in state_dict["manager"].items()}
        )
        logger.info(
            "restored DiLoCo's outer state: momentum norm %.6g on this rank, "
            "torchft step %d",
            self.momentum_norm(),
            self._manager.current_step(),
        )

    def momentum_norm(self) -> float:
        """The norm of this rank's shards of the outer momentum (no collective)."""
        total = 0.0
        for f in self._fragments:
            for st in f._outer_optimizer.state.values():
                buf = st.get("momentum_buffer")
                if buf is not None:
                    local = buf.to_local() if isinstance(buf, DTensor) else buf
                    total += float(local.float().pow(2).sum())
        return total**0.5


def _trained(fragment: Any) -> list[tuple[str, torch.Tensor]]:
    """The fragment's parameters its outer optimizer steps, by name."""
    stepped = {
        id(p) for g in fragment._outer_optimizer.param_groups for p in g["params"]
    }
    return [
        (name, p)
        for name, p in fragment._model_fragment.named_parameters()
        if id(p) in stepped
    ]


def _placed_like(local: torch.Tensor, param: torch.Tensor) -> torch.Tensor:
    """``local``, this rank's shard of ``param``, as a DTensor placed like ``param``:
    plain tensors of one name on every rank would be saved once, as if replicated."""
    if not isinstance(param, DTensor):
        return local
    return DTensor.from_local(
        local,
        param.device_mesh,
        param.placements,
        run_check=False,
        shape=param.shape,
        stride=param.stride(),
    )


_NONE_KEPT = "it holds no DiLoCo outer state (saved before saves kept it)"


def _load_step(checkpoint_id: str, state: DiLoCoOuterState) -> None:
    """torchft's step alone, from the outer state at ``checkpoint_id``: when its
    momentum and reference are split into other fragments they start over, but the
    replica must still outrank a fresh one at its first quorum (``DiLoCoOuterState``)."""
    manager = state._manager
    saved = {
        OUTER: {
            "manager": {k: torch.tensor(v) for k, v in manager.state_dict().items()}
        }
    }
    dcp.load(saved, checkpoint_id=checkpoint_id)
    manager.load_state_dict({k: int(v) for k, v in saved[OUTER]["manager"].items()})
    logger.info("restored torchft step %d", manager.current_step())


def _outer_mismatch(checkpoint_id: str, state: DiLoCoOuterState) -> str | None:
    """Why the checkpoint at ``checkpoint_id`` can't give ``state`` its outer state, or
    None: it holds none, or one split into other fragments (another
    ``num_fragments``, or a model split another way)."""
    # The reader dcp.load picks for this folder: a URL's through fsspec.
    reader = (
        dcp.FsspecReader(checkpoint_id)
        if "://" in checkpoint_id
        else dcp.FileSystemReader(checkpoint_id)
    )
    fqns = reader.read_metadata().state_dict_metadata
    saved: dict[str, set[str]] = {}
    for fqn in fqns:
        parts = fqn.split(".", 3)
        if parts[0] == OUTER and len(parts) == 4 and parts[2] == "original_parameters":
            saved.setdefault(parts[1], set()).add(parts[3])
    if not saved or f"{OUTER}.manager.step" not in fqns:
        return _NONE_KEPT
    live = {
        f"fragment_{i}": set(f.original_parameters)
        for i, f in enumerate(state._fragments)
    }
    if saved != live:
        return (
            f"its DiLoCo outer state is split into {len(saved)} fragment(s) of other "
            f"parameters than this run's {len(live)}"
        )
    return None


class TorchFTCheckpointManager(CheckpointManager):
    """CheckpointManager with TorchFT fault tolerance support.

    There are two types of checkpoints when TorchFT is enabled:

    1. **Full persistent checkpoint** — saved by the replica with
       ``ft_manager.participating_rank() == 0``. Contains model, optimizer,
       lr_scheduler, dataloader, and train_state.

    2. **Per-replica checkpoint** — contains only the dataloader and is
       saved/loaded by all replicas to/from their own folder, prefixed with
       the ``ft_replica_id``.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(CheckpointManager.Config):
        enable_ft_dataloader_checkpoints: bool = True
        """
        Warning: Disabling this can have fault tolerant replicas training
        over the same data multiple times. Use it with caution if training
        over the same data is acceptable.

        Used to enable checkpointing the dataloader index for fault tolerant
        training with torchft. If enabled, data loader state is checkpointed.
        Otherwise, replicas will train over the same data multiple times,
        which can result in overfitting.
        """

    def __init__(
        self,
        config: Config,
        *,
        model_parts: list[nn.Module],
        optimizers: OptimizersContainer,
        lr_schedulers: LRSchedulersContainer,
        ema: EMAContainer | None,
        extra_states: dict[str, Any],
        sd_adapter: BaseStateDictAdapter | None,
        base_folder: str = "",
        ft_manager: TorchFTManager | None = None,
    ) -> None:
        # Initialize the base checkpoint manager (without FT)
        super().__init__(
            config,
            model_parts=model_parts,
            optimizers=optimizers,
            lr_schedulers=lr_schedulers,
            ema=ema,
            extra_states=extra_states,
            sd_adapter=sd_adapter,
            base_folder=base_folder,
        )

        self.ft_manager = (
            ft_manager.manager if ft_manager and ft_manager.enabled else None
        )
        self.enable_ft_dataloader_checkpoints = (
            self.ft_manager and config.enable_ft_dataloader_checkpoints
        )

        if self.ft_manager and not self.enable_ft_dataloader_checkpoints:
            logger.warning(
                "Fault tolerance is enabled but enable_ft_dataloader_checkpoints "
                "is False. This means replicas can retrain over the same data "
                "multiple times, which can result in overfitting."
            )

        if self.ft_manager:
            optimizers.init_cache_state_dict()
            # PanocularAI fork (FORK-DELTA.md): with rank0_synchronization_only,
            # replicas of different sharding degrees heal each other, so the
            # state they exchange in memory is unsharded. getattr: not every
            # ft_manager carries the field (upstream's test double does not).
            full_state_dict = getattr(ft_manager, "rank0_synchronization_only", False)

            def state_dict():
                assert isinstance(optimizers, TorchFTOptimizersContainer)
                optimizers._refresh_cached_state_dict()
                ret = {}
                for k, v in self.states.items():
                    if k in {MODEL, OPTIMIZER, LR_SCHEDULER, TRAIN_STATE, EMA}:
                        ret[k] = v.state_dict()
                return _unshard(ret) if full_state_dict else ret

            def load_state_dict(state_dict):
                assert state_dict is not None
                for k, v in state_dict.items():
                    if full_state_dict:
                        v = _reshard_like(v, self.states[k].state_dict())
                    self.states[k].load_state_dict(v)

            # pyrefly: ignore [missing-attribute]
            self.ft_manager.set_state_dict_fns(load_state_dict, state_dict)
            assert ft_manager is not None
            self.ft_replica_id = ft_manager.replica_id

        # The full checkpoint this trainer resumed from: DiLoCo's outer state, which
        # exists only once DiLoCo is built, is loaded from it then (track_outer_state).
        self._resumed_from: str | None = None

        # FT may need staging even without async_with_pinned_mem
        if self.enable_ft_dataloader_checkpoints:
            if DATALOADER not in extra_states:
                raise ValueError(
                    "fault-tolerant dataloader checkpointing requires "
                    f"extra_states[{DATALOADER!r}]"
                )
            self.enable_staging = True
            self.ft_states = {DATALOADER: extra_states[DATALOADER]}

            # FT needs gloo pg for async dataloader checkpoints
            if self.pg is None:
                self.pg = cast(dist.ProcessGroup, dist.new_group(backend="gloo"))

    def _save(self, curr_step: int, last_step: bool = False) -> bool:
        # FT dataloader checkpoint is saved every step (not gated by interval)
        # to minimize data replay on replica failure.
        if self.enable_ft_dataloader_checkpoints:
            self._ft_save(curr_step)

        if self._is_checkpoint_owner():
            optimizers = self.states[OPTIMIZER]
            if isinstance(optimizers, TorchFTOptimizersContainer):
                # PanocularAI fork (FORK-DELTA.md): the optimizer saves its cached state
                # dict, whose scalars (each group's lr) are those of its last refresh,
                # which only a heal triggered; a resume took its first step at that lr.
                optimizers._refresh_cached_state_dict()
            saved = super()._save(curr_step, last_step)
            outer = self.states.get(OUTER)
            if saved and isinstance(outer, DiLoCoOuterState):
                logger.info(
                    "step %d keeps DiLoCo's outer state: momentum norm %.6g on this rank",
                    curr_step,
                    outer.momentum_norm(),
                )
            return saved
        assert self.ft_manager is not None
        logger.info(
            "Replica %s doesn't save the full checkpoint.",
            # pyrefly: ignore [missing-attribute]
            self.ft_manager.participating_rank(),
        )
        # The per-replica dataloader checkpoint above is a side channel, not the
        # checkpoint this return value describes, so a replica that skipped the
        # full save reports False.
        return False

    def _states_to_load(self, model_only: bool) -> dict[str, Any]:
        """The base class's, except that an excluded DiLoCo outer state need not be
        there yet: it joins the states after the load (``track_outer_state``, which
        honours the exclusion itself)."""
        if model_only or OUTER in self.states:
            return super()._states_to_load(model_only)
        excluded = [k for k in self.exclude_from_loading if k != OUTER]
        for key in excluded:
            if key not in self.states:
                raise ValueError(f"{key} not found in state_dict.")
        return {k: v for k, v in self.states.items() if k not in excluded}

    def track_outer_state(self, diloco: Any) -> None:
        """Keep ``diloco``'s outer state in saves from now on, and restore it from the
        checkpoint this trainer resumed from. Called once DiLoCo is built, after the
        load: ``DiLoCo.__init__`` takes the loaded weights as its reference, which the
        restored ``original_parameters`` then replace."""
        state = DiLoCoOuterState(diloco)
        self.states[OUTER] = state
        if self._resumed_from is None or OUTER in self.exclude_from_loading:
            return
        self._load_checkpoint(
            {OUTER: state}, self._resumed_from, from_hf=False, from_quantized=False
        )

    def _load_checkpoint(
        self,
        states: dict[str, Any],
        checkpoint_id: str,
        *,
        from_hf: bool,
        from_quantized: bool,
    ) -> None:
        if not from_hf and OPTIMIZER in states:
            self._resumed_from = checkpoint_id
        mismatch = (
            _outer_mismatch(checkpoint_id, states[OUTER]) if OUTER in states else None
        )
        if mismatch is not None:
            logger.warning(
                "%s: %s, so DiLoCo's outer momentum starts over",
                checkpoint_id,
                mismatch,
            )
            if mismatch != _NONE_KEPT:  # split otherwise, with the step kept
                _load_step(checkpoint_id, states[OUTER])
            states = {k: v for k, v in states.items() if k != OUTER}
            if not states:
                return
        # The dataloader comes from the per-replica checkpoint instead, and only
        # when this load includes it (not excluded, not a model-only load).
        load_ft_dataloader = bool(self.enable_ft_dataloader_checkpoints) and (
            DATALOADER in states
        )
        if load_ft_dataloader:
            states = {k: v for k, v in states.items() if k != DATALOADER}
        super()._load_checkpoint(
            states,
            checkpoint_id,
            from_hf=from_hf,
            from_quantized=from_quantized,
        )
        if load_ft_dataloader and not from_hf:
            load_step = self._parse_step(checkpoint_id.rsplit("/", 1)[-1])
            if load_step is not None:
                self._ft_load(load_step)

    def _wait_for_saving(self) -> None:
        # _ft_save() always uses AsyncMode.ASYNC (regardless of self.async_mode),
        # so save_future can exist even when self.async_mode is DISABLED. The DCP
        # manager would incorrectly raise in that case, so we override to handle
        # it. BaseCheckpointManager.maybe_wait_for_saving has already checked
        # that save_future is set; assert to narrow it for the type checker.
        assert self.save_future is not None
        self.save_future.result()
        # ASYNC_WITH_PINNED_MEM: the stager manages the future's lifecycle;
        # all other modes (ASYNC, DISABLED with FT) should clear the future.
        if self.async_mode != AsyncMode.ASYNC_WITH_PINNED_MEM:
            self.save_future = None

    def _is_checkpoint_owner(self) -> bool:
        if self.ft_manager is None:
            return True
        # A missing participating rank does not grant checkpoint ownership.
        # pyrefly: ignore [missing-attribute]
        return self.ft_manager.participating_rank() == 0

    def _should_purge(self) -> bool:
        return super()._should_purge() and self._is_checkpoint_owner()

    def _ft_folder(self) -> str:
        return filesystem.join(self.folder, f"ft-replicat-{self.ft_replica_id}")

    def _ft_save(self, step: int) -> None:
        begin = time.monotonic()
        self.maybe_wait_for_saving()
        checkpoint_id = self._create_checkpoint_id(step, folder=self._ft_folder())
        result = self.dcp_save(
            self.ft_states, checkpoint_id=checkpoint_id, async_mode=AsyncMode.ASYNC
        )
        # AsyncMode.ASYNC always yields a plain Future; the AsyncSaveResponse and
        # None arms of dcp_save's return type belong to the other modes.
        assert isinstance(result, Future)
        self.save_future = result
        logger.info(f"Staging torchft checkpoint took {time.monotonic() - begin} secs.")

    def _ft_load(self, max_step: int) -> None:
        step = self._find_load_step(folder=self._ft_folder(), max_step=max_step)
        if step == -1:
            return

        begin = time.monotonic()
        logger.info(f"Loading the FT checkpoint at step {step}.")
        checkpoint_id = self._create_checkpoint_id(step, folder=self._ft_folder())
        super()._load_checkpoint(
            self.ft_states,
            checkpoint_id=checkpoint_id,
            from_hf=False,
            from_quantized=False,
        )
        GarbageCollector.collect("GC collection for checkpoint loading.")
        logger.info(
            f"Finished loading the torchft checkpoint in "
            f"{time.monotonic() - begin:.2f} seconds."
        )
