"""Training speed: houssem_torch's engine vs our PyTorch training step.

    python scripts/bench_houssem_vs_torch.py configs/thin_slice.yaml --steps 2000

Every contender trains the same model from the same config on the SAME
batches (length buckets from src/houssem/batches.py), with the same LR
schedule, Adam settings, gradient clipping and fp16:

    houssem        houssem_torch engine (src/training/train_houssem.py's step)
    torch          our train.py step: autocast + GradScaler + clip + Adam
    torch.compile  the same step with torch.compile(model)

They take turns in chunks of --chunk steps (a T4 throttles at its power
cap, so a contender running last would see a hotter, slower GPU). Each
contender's first pass over every bucket shape is warm-up (compilation) and
is timed separately. Afterwards each model's validation loss is computed on
the same batches as a sanity check that they trained alike.

Writes <out>/bench_houssem_vs_torch.json.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from src.houssem.batches import BucketBatcher  # noqa: E402
from src.houssem.contract import make_contract  # noqa: E402
from src.training.train_houssem import load_data, lr_schedule, resolve_config  # noqa: E402


def gpu_state():
    try:
        import subprocess
        q = "clocks.sm,temperature.gpu,power.draw"
        out = subprocess.run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10).stdout
        return out.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        return "n/a"


class HoussemContender:
    name = "houssem"

    def __init__(self, contract, lr_at, pad):
        from houssem_torch.backends.cuda import engine
        self.step = engine.build(contract)
        self.lr_at, self.pad = lr_at, pad
        self.n = 0

    def train(self, batch):
        self.n += 1
        self.step(*batch, lr=self.lr_at(self.n))

    def sync(self):
        from houssem_torch.backends.cuda import driver
        driver.synchronize()

    def val_loss(self, val_batches):
        total = count = 0.0
        for b in val_batches:
            n = int((b[2] != self.pad).sum())
            total += self.step.evaluate(*b) * n
            count += n
        return total / count

    def memory(self):
        return self.step.memory_bytes()


class TorchContender:
    def __init__(self, cfg, vocab, pad, lr_at, compile_model):
        from src.model.transformer import build_model
        from src.training.loss import LabelSmoothedCrossEntropy
        self.name = "torch.compile" if compile_model else "torch"
        self.dev = torch.device("cuda")
        self.model = build_model(cfg["model"], vocab, pad).to(self.dev)
        self.fwd = torch.compile(self.model, dynamic=False) if compile_model else self.model
        self.crit = LabelSmoothedCrossEntropy(vocab, cfg["training"]["label_smoothing"], pad)
        self.opt = torch.optim.Adam(self.model.parameters(), betas=(0.9, 0.98), eps=1e-9)
        self.scaler = torch.amp.GradScaler("cuda")
        self.clip = cfg["training"].get("grad_clip")
        self.lr_at, self.pad, self.vocab = lr_at, pad, vocab
        self.n = 0

    def _tensors(self, batch):
        # Drop the all-padding filler rows (the engine needs fixed shapes,
        # PyTorch does not): our attention masks a row with no real key to
        # -inf everywhere, which gives NaN.
        keep = (batch[0] != self.pad).any(axis=1)
        return [torch.from_numpy(a[keep].astype(np.int64)).to(self.dev, non_blocking=True)
                for a in batch]

    def train(self, batch):
        self.n += 1
        src, tgt_in, tgt_out = self._tensors(batch)
        self.model.train()
        self.opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            logits = self.fwd(src, tgt_in)
            loss = self.crit(logits.reshape(-1, self.vocab), tgt_out.reshape(-1))
        self.scaler.scale(loss).backward()
        if self.clip:
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        for g in self.opt.param_groups:
            g["lr"] = self.lr_at(self.n)
        self.scaler.step(self.opt)
        self.scaler.update()

    def sync(self):
        torch.cuda.synchronize()

    @torch.no_grad()
    def val_loss(self, val_batches):
        self.model.eval()
        total = count = 0.0
        for b in val_batches:
            src, tgt_in, tgt_out = self._tensors(b)
            with torch.amp.autocast("cuda"):
                logits = self.fwd(src, tgt_in)
                loss = self.crit(logits.reshape(-1, self.vocab), tgt_out.reshape(-1))
            n = int((tgt_out != self.pad).sum())
            total += float(loss) * n
            count += n
        return total / count

    def memory(self):
        return None      # measured per chunk in main() (peak while it trains)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", nargs="?", default="configs/thin_slice.yaml")
    ap.add_argument("--steps", type=int, default=2000, help="timed steps per contender")
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", default="checkpoints/bench")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    # One static graph per batch shape (5 buckets, partial batches, eval).
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
    if hasattr(torch._dynamo.config, "recompile_limit"):
        torch._dynamo.config.recompile_limit = 64

    cfg = resolve_config(a.config)
    tokenizer, _, train_set, val_set = load_data(cfg)
    pad, vocab = tokenizer.pad_id, tokenizer.vocab_size
    contract = make_contract(cfg, tokenizer,
                             lengths=list(train_set.lengths) + list(val_set.lengths))
    train_b = BucketBatcher(train_set, contract["batches"], pad, cfg["seed"])
    val_b = BucketBatcher(val_set, contract["batches"], pad, cfg["seed"])
    lr_at = lr_schedule(cfg)

    # The same batch sequence for everyone, built once (no data cost timed).
    need, plan, epoch = a.steps, [], 1
    while len(plan) < need:
        plan += train_b.epoch_plan(epoch)
        epoch += 1
    batches = [train_b.arrays(b, idx) for b, idx in plan[:need]]
    tokens = [int((b[2] != pad).sum()) for b in batches]
    val_batches = [val_b.arrays(b, idx) for b, idx in val_b.all_batches()]
    # Warm-up batches: one per shape any contender will see (compiles every shape).
    # The torch contenders drop a bucket's filler rows, so its last, partial batch
    # (len(members) % rows real rows, the same every epoch) is a shape of its own:
    # without warming it up, torch.compile recompiled inside the timed steps.
    warm = {}
    for b, idx in train_b.epoch_plan(10 ** 6):
        warm.setdefault((b, len(idx)), train_b.arrays(b, idx))
    print(f"{a.config}: {need} timed steps per contender on {len(contract['batches'])} "
          f"buckets {contract['batches']}, {sum(tokens):,} target tokens")

    contenders = [HoussemContender(contract, lr_at, pad),
                  TorchContender(cfg, vocab, pad, lr_at, False)]
    if not a.no_compile:
        contenders.append(TorchContender(cfg, vocab, pad, lr_at, True))
    res = {c.name: {"seconds": 0.0, "steps": 0, "tokens": 0} for c in contenders}
    for c in contenders:
        c.sync()
        t0 = time.perf_counter()
        for w in warm.values():
            c.train(w)
        c.sync()
        res[c.name]["warmup_seconds"] = time.perf_counter() - t0
        print(f"  warm-up {c.name}: {res[c.name]['warmup_seconds']:.1f} s")

    print(f"GPU before: {gpu_state()}")
    pos = 0
    rnd = 0
    while pos < need:
        chunk = list(range(pos, min(pos + a.chunk, need)))
        order = contenders[rnd % len(contenders):] + contenders[:rnd % len(contenders)]
        for c in order:
            c.sync()
            if isinstance(c, TorchContender):
                torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            for i in chunk:
                c.train(batches[i])
            c.sync()
            r = res[c.name]
            if isinstance(c, TorchContender):
                r["peak"] = max(r.get("peak", 0), torch.cuda.max_memory_allocated())
            r["seconds"] += time.perf_counter() - t0
            r["steps"] += len(chunk)
            r["tokens"] += sum(tokens[i] for i in chunk)
        pos += len(chunk)
        rnd += 1
        if rnd % 5 == 0:
            print(f"  {pos}/{need} steps | " + " | ".join(
                f"{n} {r['tokens'] / r['seconds']:,.0f} tok/s" for n, r in res.items()))
    print(f"GPU after: {gpu_state()}")

    for c in contenders:
        r = res[c.name]
        r["ms_per_step"] = 1000 * r["seconds"] / r["steps"]
        r["tgt_tokens_per_second"] = r["tokens"] / r["seconds"]
        r["val_loss"] = c.val_loss(val_batches)
        mem = c.memory() if c.memory() is not None else r.pop("peak")
        r["memory_mb"] = mem / 2 ** 20
    base = res["torch"]["seconds"]
    print(f"\n{'contender':<14} {'ms/step':>8} {'tgt tok/s':>11} {'vs torch':>9} "
          f"{'warm-up s':>10} {'memory MB':>10} {'val loss':>9}")
    for n, r in res.items():
        r["speedup_vs_torch"] = base / r["seconds"]
        print(f"{n:<14} {r['ms_per_step']:8.2f} {r['tgt_tokens_per_second']:11,.0f} "
              f"{r['speedup_vs_torch']:8.2f}x {r['warmup_seconds']:10.1f} "
              f"{r['memory_mb']:10.0f} {r['val_loss']:9.4f}")
    print("(memory: torch = PyTorch's peak allocation while that contender trains, "
          "which also counts the other torch model's weights and Adam state, a few "
          "tens of MB here; houssem = device memory held by the engine. val loss: "
          "after the same steps on the same batches)")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_houssem_vs_torch.json").write_text(json.dumps(
        {"config": a.config, "steps": need, "chunk": a.chunk,
         "buckets": contract["batches"], "results": res}, indent=2), encoding="utf-8")
    print(f"-> {out / 'bench_houssem_vs_torch.json'}")


if __name__ == "__main__":
    main()
