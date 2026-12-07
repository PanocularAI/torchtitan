# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Healing between replicas of different sharding degrees (PanocularAI fork).

With ``rank0_synchronization_only`` the state that TorchFT moves between
replicas in memory is unsharded, so a replica sharded two ways can heal one that
is not sharded, and the other way around. A single-rank test cannot see this: a
local ``Shard(0)`` shard is the whole tensor there. These run on a 2-rank gloo
mesh, with an odd number of rows so the shards are uneven.
"""

import copy
import tempfile
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn as nn
from torch.distributed.tensor import distribute_tensor, DTensor, Shard
from torch.testing._internal.distributed._tensor.common_dtensor import (
    DTensorTestBase,
    with_comms,
)

from torchtitan.components.optim import AdamW, LRSchedulersContainer
from torchtitan.experiments.torchft.checkpoint import TorchFTCheckpointManager
from torchtitan.experiments.torchft.optimizer import TorchFTOptimizersContainer


class _FTManager:
    """The fields TorchFTCheckpointManager reads from a TorchFTManager."""

    def __init__(self, *, replica_id: int) -> None:
        self.enabled = True
        self.replica_id = replica_id
        self.use_async_quorum = True
        self.rank0_synchronization_only = True
        self.manager = mock.MagicMock()
        self.manager.participating_rank.return_value = 0
        self.manager.should_commit.return_value = True


class TestRank0SynchronizationHealing(DTensorTestBase):
    @property
    def world_size(self) -> int:
        return 2

    @property
    def backend(self) -> str:
        return "gloo"

    @property
    def device_type(self) -> str:
        return "cpu"

    def _replica(self, *, replica_id: int, sharded: bool) -> SimpleNamespace:
        torch.manual_seed(replica_id)
        model = nn.Linear(3, 5)  # 5 rows: uneven Shard(0) across 2 ranks
        if sharded:
            mesh = self.build_device_mesh()
            for name, param in list(model.named_parameters()):
                setattr(
                    model,
                    name,
                    nn.Parameter(distribute_tensor(param.detach(), mesh, [Shard(0)])),
                )
        ft_manager = _FTManager(replica_id=replica_id)
        optimizers = TorchFTOptimizersContainer(
            TorchFTOptimizersContainer.Config(
                optimizers=[
                    AdamW.Config(
                        pattern=r".*",
                        lr=0.08,
                        weight_decay=0.0,
                        fused=False,
                        foreach=False,
                    )
                ],
            ),
            model_parts=[model],
        )
        optimizers.configure_fault_tolerance(ft_manager)
        schedulers = LRSchedulersContainer.Config(warmup_steps=0).build(
            optimizers=optimizers, training_steps=8
        )
        folder = tempfile.mkdtemp()
        checkpoint = TorchFTCheckpointManager(
            TorchFTCheckpointManager.Config(
                folder=folder,
                keep_latest_k=0,
                initial_load_model_only=False,
                enable_ft_dataloader_checkpoints=False,
            ),
            model_parts=[model],
            optimizers=optimizers,
            lr_schedulers=schedulers,
            ema=None,
            extra_states={},
            sd_adapter=None,
            ft_manager=ft_manager,
        )
        self.addCleanup(checkpoint.close)
        (
            load_state_dict,
            state_dict,
        ) = ft_manager.manager.set_state_dict_fns.call_args.args
        return SimpleNamespace(
            model=model,
            optimizer=optimizers,
            scheduler=schedulers,
            state_dict=state_dict,
            load_state_dict=load_state_dict,
        )

    @staticmethod
    def _step(replica: SimpleNamespace) -> None:
        for param in replica.model.parameters():
            param.grad = torch.ones_like(param)
        replica.optimizer.step()
        replica.scheduler.step()

    @staticmethod
    def _full(tensor: torch.Tensor) -> torch.Tensor:
        return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor

    def _assert_same_state(self, a: SimpleNamespace, b: SimpleNamespace) -> None:
        for (name, pa), (_, pb) in zip(
            a.model.named_parameters(), b.model.named_parameters()
        ):
            torch.testing.assert_close(
                self._full(pa), self._full(pb), rtol=0, atol=0, msg=name
            )
            state_a = a.optimizer.optimizers[0].state[pa]
            state_b = b.optimizer.optimizers[0].state[pb]
            for key in ("exp_avg", "exp_avg_sq", "step"):
                torch.testing.assert_close(
                    self._full(state_a[key]),
                    self._full(state_b[key]),
                    rtol=0,
                    atol=0,
                    msg=f"{name}.{key}",
                )
        self.assertEqual(
            a.optimizer.optimizers[0].param_groups[0]["lr"],
            b.optimizer.optimizers[0].param_groups[0]["lr"],
        )

    def _heal(self, *, source_sharded: bool) -> None:
        source = self._replica(replica_id=0, sharded=source_sharded)
        joining = self._replica(replica_id=1, sharded=not source_sharded)
        for _ in range(3):
            self._step(source)

        payload = copy.deepcopy(source.state_dict())
        for value in payload["model"].values():
            self.assertNotIsInstance(value, DTensor)
        joining.load_state_dict(payload)
        self._assert_same_state(source, joining)

        # The first update after healing matches the healthy replica's.
        self._step(source)
        self._step(joining)
        self._assert_same_state(source, joining)

    @with_comms
    def test_sharded_replica_heals_unsharded_replica(self):
        self._heal(source_sharded=True)

    @with_comms
    def test_unsharded_replica_heals_sharded_replica(self):
        self._heal(source_sharded=False)
