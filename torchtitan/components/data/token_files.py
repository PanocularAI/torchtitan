# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Pretokenized token files, read at a position that follows the training step.

A token-file directory holds ``index.json`` and the shards it lists
(``tokens-NNNNN.bin``: little-endian uint32, no header). Documents are
concatenated, each tokenized with BOS (when the tokenizer has one) and EOS, and
run on across shard ends.

A sample is ``max_context_length`` tokens of that stream (sample ``j`` starts at
token ``j * max_context_length``), plus the next token for its last label.
Samples are shuffled by an index permutation, reshuffled each epoch, and read in
blocks of positions in that order::

    step s (0-based)  reads positions [s * step_samples, (s + 1) * step_samples)
    an island         reads its slice [offset, offset + its samples) of each block
    a DP rank         reads its equal part of the island's slice, microbatch by
                      microbatch

So a rank's samples depend only on the seed, the step, the island's slice and the
rank, never on a saved cursor. A run resumes from its step alone, even with another
number of GPUs per island, as long as each island keeps its samples per step.
Islands that step at different rates still read disjoint samples.

The trainer places the loader before every step (``seek``) with the island's own
DP rank and size. The fault-tolerant trainer builds data loaders with ranks counted
across replica groups, which cannot say where an island of another size starts;
and a replica that heals from a peer takes the peer's step mid-run.
"""

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import grain.python as grain
import numpy as np
from grain import experimental as grain_experimental

from torchtitan.components.data.collators import TextCollator
from torchtitan.components.data.dataset import TextSequence
from torchtitan.components.data.loader import BaseDataLoader
from torchtitan.components.data.types import DatasetBuildContext, TrainingMicrobatch
from torchtitan.components.loss import IGNORE_INDEX
from torchtitan.components.tokenizer import BaseTokenizer

logger = logging.getLogger(__name__)

INDEX = "index.json"
FORMAT = 1


def rank_positions(
    step: int,
    *,
    step_samples: int,
    offset: int,
    island_samples: int,
    dp_rank: int,
    dp_size: int,
) -> range:
    """The sample positions DP rank ``dp_rank`` of an island reads at ``step``.

    The island reads ``island_samples`` per step from ``offset`` in each block of
    ``step_samples``; its ranks split that slice into equal consecutive parts.
    """
    if island_samples % dp_size:
        raise ValueError(
            f"{island_samples} samples per step do not split over {dp_size} DP ranks"
        )
    if offset < 0 or offset + island_samples > step_samples:
        raise ValueError(
            f"an island reading {island_samples} samples per step from offset "
            f"{offset} runs past the {step_samples} samples all islands read per step"
        )
    per_rank = island_samples // dp_size
    start = step * step_samples + offset + dp_rank * per_rank
    return range(start, start + per_rank)


class TokenFiles:
    """The token stream of one token-file directory, memory-mapped."""

    def __init__(self, path: str | Path) -> None:
        root = Path(path)
        index = json.loads((root / INDEX).read_text())
        if (index.get("format"), index.get("dtype"), index.get("byteorder")) != (
            FORMAT,
            "uint32",
            "little",
        ):
            raise ValueError(
                f"{root / INDEX}: not token files this reader knows (format "
                f"{index.get('format')!r}, {index.get('dtype')!r}, "
                f"{index.get('byteorder')!r})"
            )
        self.index: dict[str, Any] = index
        self.bos_id: int | None = index["bos_id"]
        self.eos_id: int | None = index["eos_id"]
        self._shards = []
        for shard in index["shards"]:
            tokens = np.memmap(root / shard["path"], dtype="<u4", mode="r")
            if len(tokens) != shard["tokens"]:
                raise ValueError(
                    f"{root / shard['path']} holds {len(tokens)} tokens, "
                    f"{INDEX} says {shard['tokens']}"
                )
            self._shards.append(tokens)
        self._starts = np.cumsum([0] + [len(s) for s in self._shards])
        self.num_tokens = int(self._starts[-1])

    def read(self, start: int, count: int) -> np.ndarray:
        """``count`` tokens from ``start``, across shard ends."""
        if start < 0 or start + count > self.num_tokens:
            raise IndexError(f"tokens [{start}, {start + count}) of {self.num_tokens}")
        out = np.empty(count, dtype=np.int64)
        shard = int(np.searchsorted(self._starts, start, side="right")) - 1
        done = 0
        while done < count:
            at = start + done - int(self._starts[shard])
            take = min(count - done, len(self._shards[shard]) - at)
            out[done : done + take] = self._shards[shard][at : at + take]
            done += take
            shard += 1
        return out


def token_row(
    files: TokenFiles,
    samples: list[int],
    *,
    max_context_length: int,
    max_num_documents: int | None,
) -> TextSequence:
    """The samples ``samples``, one after another, as one row.

    Labels are the next token, ignored where the input is EOS or the label is BOS
    (with one token for both, only where it is followed by itself): training on raw
    text never predicts across documents. Positions restart at
    each sample and each document, as packed raw text's do; with a cap on
    documents per row, the documents past it join the one before.
    """
    windows = [
        files.read(j * max_context_length, max_context_length + 1) for j in samples
    ]
    input_ids = np.concatenate([w[:-1] for w in windows])
    labels = np.concatenate([w[1:] for w in windows])

    sample_starts = np.zeros(len(input_ids), dtype=np.bool_)
    sample_starts[::max_context_length] = True
    doc_starts = np.zeros(len(input_ids), dtype=np.bool_)
    if files.eos_id is not None and files.eos_id == files.bos_id:
        # One token both ends a document and starts one (GPT-2's <|endoftext|>): only
        # the pair, EOS then BOS, is a boundary. Masking every EOS input or BOS label
        # would never train a document's first token or its EOS.
        cross = (input_ids == files.eos_id) & (labels == files.eos_id)
        labels[cross] = IGNORE_INDEX
        doc_starts[1:] |= cross[:-1]
    else:
        if files.eos_id is not None:
            ends = input_ids == files.eos_id
            labels[ends] = IGNORE_INDEX
            doc_starts[1:] |= ends[:-1]
        if files.bos_id is not None:
            labels[labels == files.bos_id] = IGNORE_INDEX
            doc_starts |= input_ids == files.bos_id
    doc_starts &= ~sample_starts
    if max_num_documents is not None:
        room = max_num_documents - len(samples)
        if room < 0:
            raise ValueError(
                f"max_num_documents={max_num_documents} is below the "
                f"{len(samples)} samples in one microbatch"
            )
        doc_starts[np.flatnonzero(doc_starts)[room:]] = False
    starts = sample_starts | doc_starts

    at = np.arange(len(input_ids))
    positions = at - np.maximum.accumulate(np.where(starts, at, 0))
    return TextSequence(input_ids=input_ids, labels=labels, positions=positions)


class TokenFileDataLoader(BaseDataLoader):
    """Microbatches of token files at the positions ``rank_positions`` gives."""

    @dataclass(kw_only=True, slots=True)
    class Config(BaseDataLoader.Config):
        path: str
        """The directory holding ``index.json`` and its shards."""
        step_samples: int | None = None
        """Samples all islands read per step together. None: this island reads
        alone (its own samples per step)."""
        offset: int = 0
        """Where this island's samples start in each step's block."""
        island_samples: int | None = None
        """Samples this island reads per step, as whoever laid out the slices counted
        them. The loader refuses to read a slice of another size, which would run into
        the next island's or leave samples unread. None: not checked."""
        seed: int = 42
        shuffle: bool = True
        num_prefetch_microbatches: int = 2

    def __init__(
        self,
        config: Config,
        *,
        dp_world_size: int,
        dp_rank: int,
        tokenizer: BaseTokenizer,
        max_context_length: int,
        num_tokens_per_microbatch: int,
        **kwargs: Any,
    ) -> None:
        # seek() places the loader with the island's own DP rank and size.
        del dp_world_size, dp_rank, kwargs
        if num_tokens_per_microbatch % max_context_length:
            raise ValueError(
                f"num_tokens_per_microbatch={num_tokens_per_microbatch} is not a "
                f"whole number of {max_context_length}-token samples"
            )
        self._config = config
        self.max_num_documents = config.max_num_documents
        self._files = TokenFiles(config.path)
        self._context = max_context_length
        self._samples_per_microbatch = num_tokens_per_microbatch // max_context_length
        num_samples = (self._files.num_tokens - 1) // max_context_length
        if num_samples == 0:
            raise ValueError(
                f"{config.path}: {self._files.num_tokens} tokens make no "
                f"{max_context_length}-token sample"
            )
        order = grain.MapDataset.range(num_samples)
        if config.shuffle:
            order = order.shuffle(seed=config.seed)
        self._order = order.repeat()  # reshuffled each epoch
        self._collator = TextCollator.Config().build(
            context=DatasetBuildContext(
                tokenizer=tokenizer,
                max_context_length=max_context_length,
                num_tokens_per_microbatch=num_tokens_per_microbatch,
                read_options=grain.ReadOptions(),
                max_num_documents=config.max_num_documents,
                num_mtp_layers=config.num_mtp_layers,
            )
        )
        self._iterator: Iterator[TrainingMicrobatch] | None = None
        self._origin: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._pulled = 0
        self._logged = False

    def seek(
        self, step: int, *, microbatches_per_step: int, dp_rank: int, dp_size: int
    ) -> None:
        """Read step ``step`` (0-based) next, as DP rank ``dp_rank`` of ``dp_size``
        in this island, with ``microbatches_per_step`` microbatches a step.

        A no-op when the loader is already there; otherwise the reads queued so far
        are dropped and reading restarts at ``step``.
        """
        here = (step, microbatches_per_step, dp_rank, dp_size)
        if self._iterator is not None and self._position() == here:
            return
        island = microbatches_per_step * self._samples_per_microbatch * dp_size
        expected = self._config.island_samples
        if expected is not None and island != expected:
            raise ValueError(
                f"this island reads {island} samples per step ({microbatches_per_step} "
                f"microbatches of {self._samples_per_microbatch} on {dp_size} DP ranks), "
                f"but its slice of the token files holds {expected}"
            )
        step_samples = self._config.step_samples or island
        rank_positions(  # refuses a slice that does not fit
            step,
            step_samples=step_samples,
            offset=self._config.offset,
            island_samples=island,
            dp_rank=dp_rank,
            dp_size=dp_size,
        )
        self._close_iterator()
        if not self._logged:
            self._logged = True
            logger.info(
                "token files %s: from step %d, this island reads samples [%d, %d) of "
                "every %d; DP rank %d of %d",
                self._config.path,
                step,
                self._config.offset,
                self._config.offset + island,
                step_samples,
                dp_rank,
                dp_size,
            )

        def microbatch(t: int) -> TrainingMicrobatch:
            positions = rank_positions(
                step + t // microbatches_per_step,
                step_samples=step_samples,
                offset=self._config.offset,
                island_samples=island,
                dp_rank=dp_rank,
                dp_size=dp_size,
            )
            first = (t % microbatches_per_step) * self._samples_per_microbatch
            samples = [
                self._sample(p)
                for p in positions[first : first + self._samples_per_microbatch]
            ]
            row = token_row(
                self._files,
                samples,
                max_context_length=self._context,
                max_num_documents=self._config.max_num_documents,
            )
            return self._collator([row])

        dataset = (
            grain.MapDataset.range(2**62)
            .map(microbatch)
            .to_iter_dataset(read_options=grain.ReadOptions())
        )
        if self._config.num_prefetch_microbatches:
            dataset = grain_experimental.ThreadPrefetchIterDataset(
                dataset, prefetch_buffer_size=self._config.num_prefetch_microbatches
            )
        self._iterator = iter(dataset)
        self._origin = here
        self._pulled = 0

    def _sample(self, position: int) -> int:
        sample = self._order[position]
        assert sample is not None  # nothing filters the order
        return int(sample)

    def _position(self) -> tuple[int, int, int, int]:
        step, per_step, dp_rank, dp_size = self._origin
        if self._pulled % per_step:
            return (-1, per_step, dp_rank, dp_size)  # mid-step: no step to name
        return (step + self._pulled // per_step, per_step, dp_rank, dp_size)

    def __iter__(self) -> Iterator[TrainingMicrobatch]:
        return self

    def __next__(self) -> TrainingMicrobatch:
        if self._iterator is None:
            raise RuntimeError(
                "TokenFileDataLoader reads where seek() places it: the trainer "
                "must call seek() before each step"
            )
        microbatch = next(self._iterator)
        self._pulled += 1
        return microbatch

    # The position follows the step: there is no data cursor to save or load.
    def state_dict(self) -> dict[str, Any]:
        return {}

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        del state_dict

    def _close_iterator(self) -> None:
        close = getattr(self._iterator, "close", None)
        if close is not None:
            close()
        self._iterator = None

    def close(self) -> None:
        self._close_iterator()
