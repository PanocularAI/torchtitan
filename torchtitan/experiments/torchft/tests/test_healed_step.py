# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""A healed replica keeps the step it healed to (PanocularAI fork, FORK-DELTA.md)."""

from types import SimpleNamespace
from typing import cast

import torch

from torchtitan.training_engine import TrainingEngine


def test_a_replica_that_heals_inside_the_optimizer_step_counts_on_from_the_peers_step():
    """A replacement island starts at step 0; at its first quorum TorchFT loads a peer's
    train state (step 290) inside ``optim.step``. Its count goes on from there, so it
    reads the data, follows the lr schedule and ends with its peers."""
    engine = cast(TrainingEngine, SimpleNamespace(num_completed_steps=0))

    def step(_loss, *, current_step):
        assert current_step == 1
        engine.load_state_dict({"step": 290, "ntokens_seen": 7})
        return torch.tensor(0.0)

    engine.loss = torch.tensor(1.0)
    engine.optim = SimpleNamespace(step=step)
    engine.sdc_replayer = None
    engine.load_state_dict = lambda sd: TrainingEngine.load_state_dict(engine, sd)

    TrainingEngine.optim_step(engine)

    assert engine.num_completed_steps == 291
