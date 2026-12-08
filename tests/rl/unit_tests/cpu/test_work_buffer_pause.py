# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""RolloutGroupWorkBuffer.pause()/resume() (PanocularAI fork, FORK-DELTA.md)."""

import asyncio

from torchtitan.rl.controller.work_buffer import RolloutGroupWorkBuffer


def test_pause_blocks_admission_until_resume() -> None:
    async def run() -> None:
        buffer = RolloutGroupWorkBuffer.Config().build(
            max_active_rollout_groups=2, window_size=None
        )
        await buffer.pause()
        waiter = asyncio.create_task(buffer.wait_for_slot())
        await asyncio.sleep(0)
        assert not waiter.done()  # a free slot is not admitted while paused

        await buffer.resume()
        assert await waiter

    asyncio.run(run())


def test_close_wakes_a_paused_waiter() -> None:
    async def run() -> None:
        buffer = RolloutGroupWorkBuffer.Config().build(
            max_active_rollout_groups=1, window_size=None
        )
        await buffer.pause()
        waiter = asyncio.create_task(buffer.wait_for_slot())
        await asyncio.sleep(0)
        await buffer.close()
        assert await waiter is False

    asyncio.run(run())
