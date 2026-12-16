# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""DiLoCo's outer state in full checkpoints (PanocularAI fork, FORK-DELTA.md)."""

import logging
from unittest.mock import create_autospec

import torch
import torch.distributed.checkpoint as dcp
from torch import nn

from torchft.local_sgd import DiLoCo
from torchft.manager import Manager
from torchft.work import _DummyWork

from torchtitan.experiments.torchft.checkpoint import (
    DiLoCoOuterState,
    OUTER,
    TorchFTCheckpointManager,
)


def _manager():
    manager = create_autospec(Manager)
    manager.errored.return_value = None
    manager.allreduce.side_effect = lambda t, should_quantize=False: _DummyWork(t)
    manager._use_async_quorum = False
    manager._rank0_synchronization_only = False
    manager.current_step.return_value = 0
    manager.should_commit.return_value = True
    return manager


def _diloco(seed: int):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(3, 4), nn.ReLU(), nn.Linear(4, 2))
    inner = torch.optim.AdamW(model.parameters(), lr=1e-2)
    outer = torch.optim.SGD(model.parameters(), lr=0.7, momentum=0.9, nesterov=True)
    diloco = DiLoCo(_manager(), [model], inner, outer, sync_every=2)
    return model, inner, diloco


def _step(model, inner):
    model(torch.rand(2, 3)).mean().backward()
    inner.step()
    inner.zero_grad()


def _momentum(diloco):
    opt = diloco._fragments[0]._outer_optimizer
    return [
        opt.state[p]["momentum_buffer"].clone() for p in opt.param_groups[0]["params"]
    ]


def _reference(diloco):
    return {k: v.clone() for k, v in diloco._fragments[0].original_parameters.items()}


def test_a_save_gives_a_cold_restart_the_outer_momentum_and_the_global_weights(
    tmp_path,
):
    model, inner, diloco = _diloco(0)
    with diloco:
        _step(model, inner)
        _step(model, inner)  # an outer step: momentum and a new global
        _step(model, inner)  # local weights move off the global
        saved = DiLoCoOuterState(diloco)
        assert saved.momentum_norm() > 0
        dcp.save({OUTER: saved}, checkpoint_id=str(tmp_path))
        momentum, reference = _momentum(diloco), _reference(diloco)
    assert not torch.equal(next(iter(reference.values())), model[0].weight.detach())

    _, _, fresh = _diloco(1)  # a cold restart: other weights, no momentum
    restored = DiLoCoOuterState(fresh)
    assert restored.momentum_norm() == 0
    dcp.load({OUTER: restored}, checkpoint_id=str(tmp_path))
    for got, want in zip(_momentum(fresh), momentum, strict=True):
        torch.testing.assert_close(got, want)
    torch.testing.assert_close(_reference(fresh), reference)


def test_a_save_before_the_first_outer_step_loads(tmp_path):
    _, _, diloco = _diloco(0)
    dcp.save({OUTER: DiLoCoOuterState(diloco)}, checkpoint_id=str(tmp_path))
    _, _, fresh = _diloco(1)
    restored = DiLoCoOuterState(fresh)
    dcp.load({OUTER: restored}, checkpoint_id=str(tmp_path))
    assert restored.momentum_norm() == 0
    torch.testing.assert_close(_reference(fresh), _reference(diloco))


def _checkpointer(resumed_from):
    manager = object.__new__(TorchFTCheckpointManager)
    manager.states = {}
    manager.exclude_from_loading = []
    manager.enable_ft_dataloader_checkpoints = False
    manager._resumed_from = resumed_from
    return manager


def test_a_resumed_trainer_gets_the_outer_state_and_an_older_save_starts_it_over(
    tmp_path, caplog
):
    model, inner, diloco = _diloco(0)
    with diloco:
        _step(model, inner)
        _step(model, inner)
        dcp.save({OUTER: DiLoCoOuterState(diloco)}, checkpoint_id=str(tmp_path / "new"))
    dcp.save(
        {"lr_scheduler": {"step": torch.tensor(8)}}, checkpoint_id=str(tmp_path / "old")
    )

    _, _, fresh = _diloco(1)
    resumed = _checkpointer(str(tmp_path / "new"))
    resumed.track_outer_state(fresh)
    assert isinstance(resumed.states[OUTER], DiLoCoOuterState)  # later saves keep it
    for got, want in zip(_momentum(fresh), _momentum(diloco), strict=True):
        torch.testing.assert_close(got, want)

    _, _, other = _diloco(2)
    before = _reference(other)
    with caplog.at_level(logging.WARNING):
        _checkpointer(str(tmp_path / "old")).track_outer_state(other)
    assert "holds no DiLoCo outer state" in caplog.text
    torch.testing.assert_close(
        _reference(other), before
    )  # its own weights stay the reference
    assert DiLoCoOuterState(other).momentum_norm() == 0

    started = _checkpointer(None)  # a fresh start loads nothing, and saves from now on
    started.track_outer_state(other)
    assert OUTER in started.states
