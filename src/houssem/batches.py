"""Exactly-shaped length-bucket batches for the houssem_torch engine.

The engine compiles one kernel set per batch shape, so every training batch
must have exactly its bucket's rows. Each pair goes to the narrowest bucket
that holds it; per epoch each bucket's pairs are shuffled and cut into
batches of its rows, the last one filled up with empty (all-padding) rows,
which add no loss and no gradient, so every pair is trained on every epoch
(a bucket with fewer pairs than rows still gets its batch); then the batch
order is shuffled. The plan is a pure function of (seed, epoch), so a
resumed run only needs the epoch and how many batches of it are done.
"""
import numpy as np

from src.houssem.contract import pair_width


class BucketBatcher:
    def __init__(self, dataset, shapes, pad_id: int, seed: int):
        """dataset: Multi30KDataset (pairs with <s> </s>); shapes: the
        contract's [rows, width, width] list."""
        self.dataset = dataset
        self.shapes = [tuple(s) for s in shapes]
        self.pad_id = pad_id
        self.seed = seed
        widths = [s[1] for s in self.shapes]
        if widths != sorted(widths):
            raise ValueError("shapes must be sorted by width")
        self.members = [[] for _ in self.shapes]
        for i, (s, t) in enumerate(dataset.lengths):
            need = pair_width(s, t)
            b = next((k for k, w in enumerate(widths) if w >= need), None)
            if b is None:
                raise ValueError(f"pair {i} needs width {need}, widest bucket "
                                 f"is {widths[-1]}")
            self.members[b].append(i)
        self.members = [np.array(m, np.int64) for m in self.members]

    def epoch_plan(self, epoch: int) -> list:
        """[(bucket, pair indices), ...] for one epoch, in training order."""
        batches = []
        for b, (rows, _, _) in enumerate(self.shapes):
            idx = self.members[b].copy()
            np.random.default_rng([self.seed, epoch, b]).shuffle(idx)
            for k in range(0, len(idx), rows):
                batches.append((b, idx[k:k + rows]))
        order = np.random.default_rng([self.seed, epoch]).permutation(len(batches))
        return [batches[k] for k in order]

    def __len__(self):
        """Batches per epoch."""
        return sum(-(-len(m) // s[0]) for m, s in zip(self.members, self.shapes))

    def arrays(self, bucket: int, idx, rows: int = None):
        """(src, tgt_in, tgt_out) int32 arrays of the bucket's shape for the
        given pairs; with rows > len(idx), the extra rows are all padding
        (they add no loss and no gradient)."""
        n_rows, width, _ = self.shapes[bucket]
        n_rows = rows or n_rows
        src = np.full((n_rows, width), self.pad_id, np.int32)
        tgt_in = np.full((n_rows, width), self.pad_id, np.int32)
        tgt_out = np.full((n_rows, width), self.pad_id, np.int32)
        for r, i in enumerate(idx):
            s, t = self.dataset[int(i)]
            s, t = s.numpy(), t.numpy()
            src[r, :len(s)] = s
            tgt_in[r, :len(t) - 1] = t[:-1]
            tgt_out[r, :len(t) - 1] = t[1:]
        return src, tgt_in, tgt_out

    def all_batches(self):
        """Every pair once, in bucket order, last batch of each bucket padded
        with empty rows (validation)."""
        for b, (rows, _, _) in enumerate(self.shapes):
            m = self.members[b]
            for k in range(0, len(m), rows):
                yield b, m[k:k + rows]
