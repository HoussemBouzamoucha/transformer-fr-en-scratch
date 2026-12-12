"""Train a config's model on houssem_torch's GPU engine (one or two GPUs).

    python src/training/train_houssem.py configs/thin_slice.yaml
    python src/training/train_houssem.py configs/thin_slice.yaml --resume
    python src/training/train_houssem.py configs/thin_slice.yaml --gpus 2
    python src/training/train_houssem.py configs/thin_slice.yaml --max-steps 300   # smoke run

Same config, tokenizer, data and LR schedule as src/training/train.py; the
forward, backward and Adam update run in houssem_torch (fused fp16 kernels,
compiled for this config's length buckets). This project still owns the
data, the schedule, evaluation and checkpoints' meaning; the engine only
sees the contract (written to <checkpoint_dir>/contract.json).

Outputs in <checkpoint_dir> (default checkpoints/<config>_houssem):
  contract.json, plan.txt              what the engine was asked to compute
  houssem_step<N>.npz                  resumable engine checkpoints (last keep_last)
  best_model.npz, final_model.npz      fp16 weights + contract (houssem_torch format)
  houssem_best.pt, houssem_final.pt    the same weights as our PyTorch checkpoints:
                                       python evaluate.py --config <cfg> --checkpoint .../houssem_best.pt
  train_summary_houssem.json           steps, time, tokens/s, best val loss / BLEU
  metrics.jsonl                        every logging.log_every steps: ms/step, tokens/s,
                                       loss, lr, grad norm, loss scale; every eval / save

Early stopping: training.early_stopping_patience N stops the run after N
evaluations in a row without the validation loss improving by more than
training.early_stopping_min_delta (default 0); best_model.npz /
houssem_best.pt keep the best step. --patience overrides the config, 0 = off.

Batching is by length bucket with a fixed number of rows per bucket (the
engine compiles per shape): training.batching "tokens" gives ~batch_tokens
tokens per batch, "sentences" gives batch_size rows. With --gpus 2 each GPU
takes its own batch (global batch doubles, as with DDP).
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import numpy as np  # noqa: E402

from src.houssem.batches import BucketBatcher  # noqa: E402
from src.houssem.contract import make_contract  # noqa: E402
from src.utils import load_config  # noqa: E402


class _Opt:
    param_groups = [{}]


def lr_schedule(cfg):
    """Our InverseSqrtScheduler's learning rate at step s (1-based)."""
    from src.training.scheduler import InverseSqrtScheduler
    sch = InverseSqrtScheduler(_Opt(), cfg["model"]["d_model"],
                               cfg["training"]["warmup_steps"])

    def lr(s):
        sch.step_num = s - 1
        sch.step()
        return sch.get_lr()
    return lr


def resolve_config(config_path, seed=None, max_steps=None, checkpoint_dir=None,
                   patience=None):
    cfg = load_config(config_path)
    if patience is not None:
        cfg["training"]["early_stopping_patience"] = patience
    if seed is not None:
        cfg["seed"] = seed
    if max_steps is not None:
        cfg["training"]["max_steps"] = max_steps
    default_dir = f"checkpoints/{Path(config_path).stem}_houssem"
    if seed is not None:
        default_dir += f"_seed{seed}"
    cfg["training"]["checkpoint_dir"] = str(checkpoint_dir or default_dir)
    return cfg


def load_data(cfg):
    from src.data.dataset import Multi30KDataset
    from src.tokenizer.loader import load_tokenizer
    tokenizer = load_tokenizer(cfg)
    data_dir = cfg["data"].get("data_dir", f"data/raw/{cfg['data']['name']}")
    max_len = cfg["data"]["max_tokens"]
    train_set = Multi30KDataset("train", data_dir, tokenizer, max_len=max_len,
                                max_pairs=cfg["data"].get("max_train_pairs"))
    val_set = Multi30KDataset("val", data_dir, tokenizer, max_len=max_len)
    return tokenizer, data_dir, train_set, val_set


def latest_checkpoint(ckpt_dir: Path):
    found = [(int(m.group(1)), p) for p in ckpt_dir.glob("houssem_step*.npz")
             if (m := re.fullmatch(r"houssem_step(\d+)\.npz", p.name))]
    return max(found)[1] if found else None


def translate_lines(translator, tokenizer, lines, max_seq_len, batch=64):
    """Greedy translations of raw French lines with the engine's decoder
    (no English-only restriction: evaluate.py on houssem_*.pt has it)."""
    from src.inference.greedy import strip_after_eos
    pad, bos, eos = tokenizer.pad_id, tokenizer.bos_id, tokenizer.eos_id
    enc = []
    for line in lines:
        ids = [bos] + tokenizer.encode(line, lang="fr") + [eos]
        if len(ids) > max_seq_len:
            ids = ids[:max_seq_len - 1] + [eos]
        enc.append(ids)
    order = sorted(range(len(enc)), key=lambda i: len(enc[i]))
    out = [None] * len(enc)
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        width = max(len(enc[i]) for i in idx)
        src = np.full((len(idx), width), pad, np.int64)
        for r, i in enumerate(idx):
            src[r, :len(enc[i])] = enc[i]
        pred = translator.translate_greedy(src, max_new_tokens=max_seq_len - 2)
        for r, i in enumerate(idx):
            out[i] = tokenizer.decode(strip_after_eos([int(t) for t in pred[r]], eos))
    return out


def worker(ctx, config_path, overrides, resume, quiet=False):
    """The training loop; one per GPU (ctx None: single GPU)."""
    from houssem_torch.backends.cuda import engine
    from houssem_torch.backends.cuda.decoder import Translator
    from src.houssem.convert import save_torch_checkpoint

    rank, world = (ctx.rank, ctx.world) if ctx else (0, 1)
    main = rank == 0
    log = print if main else (lambda *a, **k: None)
    cfg = resolve_config(config_path, **overrides)
    t, lcfg = cfg["training"], cfg.get("logging", {})
    ckpt_dir = Path(t["checkpoint_dir"])
    tokenizer, data_dir, train_set, val_set = load_data(cfg)
    contract = make_contract(cfg, tokenizer,
                             lengths=list(train_set.lengths) + list(val_set.lengths))
    if main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "contract.json").write_text(json.dumps(contract, indent=2) + "\n",
                                                encoding="utf-8")
        plan = engine.plan(contract)
        (ckpt_dir / "plan.txt").write_text(str(plan) + "\n", encoding="utf-8")
        log(plan)

    t_build = time.perf_counter()
    step = engine.build(contract, device=rank)
    build_seconds = time.perf_counter() - t_build
    if ctx:
        step.data_parallel(ctx)
    pad = tokenizer.pad_id
    train_b = BucketBatcher(train_set, contract["batches"], pad, cfg["seed"])
    val_b = BucketBatcher(val_set, contract["batches"], pad, cfg["seed"])
    n_params = sum(int(np.prod(s)) for s in step.main.shapes.values())
    log(f"Parameters: {n_params:,} | {world} GPU(s) | buckets {contract['batches']} | "
        f"{len(train_b)} batches/epoch")

    accum = t.get("accum_steps", 1)
    per_step = accum * world           # batches per optimizer step, all ranks
    lr_at = lr_schedule(cfg)
    max_steps = t["max_steps"]
    save_every = t.get("save_every_steps") or 1000
    keep_last = t.get("keep_last", 3)
    eval_every = lcfg.get("eval_every_steps") or lcfg.get("eval_every") or 1000
    record_every = lcfg.get("log_every", 100)     # metrics.jsonl, quiet or not
    log_every = eval_every if quiet else record_every
    bleu_n = lcfg.get("bleu_sentences", 500)
    m = cfg["model"]
    patience = t.get("early_stopping_patience") or 0
    min_delta = t.get("early_stopping_min_delta", 0.0)
    if patience:
        log(f"Early stopping: after {patience} evaluations (every {eval_every} steps) "
            f"without val loss improving by more than {min_delta}")

    state = {"step": 0, "epoch": 1, "pos": 0, "best_val_loss": float("inf"),
             "best_val_bleu": None, "best_step": None, "tgt_tokens": 0,
             "train_seconds": 0.0, "train_seconds_to_best": None,
             "bad_evals": 0, "stopped_early": False, "history": []}

    # metrics.jsonl: one JSON line per logging.log_every steps ("train": interval
    # ms/step and tokens/s, loss, lr, grad norm, loss scale), per evaluation
    # ("eval"), per checkpoint save ("save"), plus "start" / "end". Appends on resume.
    metrics = open(ckpt_dir / "metrics.jsonl", "a", encoding="utf-8") if main else None
    t_wall0 = time.time()

    def record(kind, **fields):
        if metrics is None:
            return
        now = time.time()
        metrics.write(json.dumps({"kind": kind, "time": round(now, 3),
                                  "wall_seconds": round(now - t_wall0, 3), **fields}) + "\n")
        metrics.flush()
    if resume:
        path = latest_checkpoint(ckpt_dir)
        if path is not None:
            state.update(engine.load(step, path))
            log(f"Resumed from {path}: step {state['step']}, epoch {state['epoch']}, "
                f"{state['pos']} batches into it")
        else:
            log(f"No checkpoint in {ckpt_dir} yet: starting from scratch")

    record("start", engine="houssem_torch", gpus=world, step=state["step"],
           parameters=n_params, build_seconds=build_seconds,
           engine_memory_mb=step.memory_bytes() / 2 ** 20, buckets=contract["batches"])
    val_src = [l.strip() for l in open(Path(data_dir) / "val.fr", encoding="utf-8")][:bleu_n]
    val_ref = [l.strip() for l in open(Path(data_dir) / "val.en", encoding="utf-8")][:bleu_n]
    translator = None

    def evaluate():
        nonlocal translator
        total, count = 0.0, 0
        for b, idx in val_b.all_batches():
            arrays = val_b.arrays(b, idx)
            n = int((arrays[2] != pad).sum())
            total += step.evaluate(*arrays) * n
            count += n
        val_loss = total / max(count, 1)
        bleu = chrf = None
        if bleu_n:
            import sacrebleu
            if translator is None:
                translator = Translator(step, batch_size=64, src_len=m["max_seq_len"])
            hyps = translate_lines(translator, tokenizer, val_src, m["max_seq_len"])
            bleu = sacrebleu.corpus_bleu(hyps, [val_ref]).score
            chrf = sacrebleu.corpus_chrf(hyps, [val_ref]).score
            for s, h, r in ([] if quiet else list(zip(val_src, hyps, val_ref))[:2]):
                log(f"    FR  {s}\n    OUT {h}\n    REF {r}")
        return val_loss, bleu, chrf

    def save():
        t_save = time.perf_counter()
        extra = {k: state[k] for k in state}
        engine.save(step, ckpt_dir / f"houssem_step{state['step']}.npz", extra=extra,
                    keep_last=keep_last)
        record("save", step=state["step"], save_seconds=time.perf_counter() - t_save)

    plan_cache = {}

    def epoch_plan(e):
        if e not in plan_cache:
            plan_cache.clear()
            plan_cache[e] = train_b.epoch_plan(e)
        return plan_cache[e]

    run_loss, run_n, t_mark = 0.0, 0, time.perf_counter()
    sample = max(1, record_every // 10)       # read the loss every `sample` steps
    mark = {k: state[k] for k in ("step", "train_seconds", "tgt_tokens")}
    while state["step"] < max_steps:
        plan = epoch_plan(state["epoch"])
        if state["pos"] + per_step > len(plan):
            state["epoch"] += 1
            state["pos"] = 0
            continue
        group = plan[state["pos"]:state["pos"] + per_step]
        state["pos"] += per_step
        # Only this rank's batches are built; the loss normaliser counts
        # every rank's target tokens (target length - 1 per pair).
        tokens = max(sum(int(train_set.lengths[int(i)][1]) - 1
                         for _, idx in group for i in idx), 1)
        mine = [train_b.arrays(b, idx) for b, idx in group[rank::world]]
        for i, a in enumerate(mine):
            step.forward_backward(*a, accumulate=i > 0, tokens=tokens)
        state["step"] += 1
        step.update(lr_at(state["step"]))
        state["tgt_tokens"] += tokens
        s = state["step"]
        if s % sample == 0:
            run_loss += step.last_loss()
            run_n += 1
        if s % record_every == 0 or s % log_every == 0:
            st = step.stats()          # reads device scalars: waits for the GPU first
            now = time.perf_counter()
            state["train_seconds"] += now - t_mark
            d_steps = s - mark["step"]
            d_sec = max(state["train_seconds"] - mark["train_seconds"], 1e-9)
            d_tok = state["tgt_tokens"] - mark["tgt_tokens"]
            train_loss = run_loss / max(run_n, 1)
            record("train", step=s, epoch=state["epoch"], train_seconds=state["train_seconds"],
                   interval_steps=d_steps, ms_per_step=1000 * d_sec / max(d_steps, 1),
                   tgt_tokens_per_second=d_tok / d_sec,
                   avg_tgt_tokens_per_second=state["tgt_tokens"] / max(state["train_seconds"], 1e-9),
                   tgt_tokens=state["tgt_tokens"], train_loss=train_loss, lr=lr_at(s),
                   grad_norm=st["grad_norm"], loss_scale=st["loss_scale"], skipped=st["skipped"])
            mark.update(step=s, train_seconds=state["train_seconds"], tgt_tokens=state["tgt_tokens"])
            if s % log_every == 0:
                log(f"step {s:6d} | epoch {state['epoch']} | lr {lr_at(s):.6f} | train loss "
                    f"{train_loss:.4f} | grad norm {st['grad_norm']:.3f} | "
                    f"loss scale {st['loss_scale']:.0f} | {1000 * d_sec / max(d_steps, 1):.1f} ms/step | "
                    f"{state['tgt_tokens'] / max(state['train_seconds'], 1e-9):,.0f} tgt tok/s")
            run_loss, run_n, t_mark = 0.0, 0, time.perf_counter()
        if s % eval_every == 0 or s == max_steps:
            state["train_seconds"] += time.perf_counter() - t_mark
            stop = False
            if main:
                t_eval = time.perf_counter()
                val_loss, bleu, chrf = evaluate()
                state["history"].append({"step": s, "val_loss": val_loss, "bleu": bleu})
                bleu_txt = f" | val BLEU (greedy) {bleu:.2f} chrF {chrf:.1f}" if bleu is not None else ""
                log(f"step {s:6d} | val loss {val_loss:.4f}{bleu_txt}")
                improved = val_loss < state["best_val_loss"] - min_delta
                if val_loss < state["best_val_loss"]:
                    state.update(best_val_loss=val_loss, best_val_bleu=bleu, best_step=s,
                                 train_seconds_to_best=state["train_seconds"])
                    engine.export(step, ckpt_dir / "best_model.npz",
                                  extra={"step": s, "val_loss": val_loss, "val_bleu": bleu})
                    if not quiet:
                        log(f"  -> best_model.npz (val loss {val_loss:.4f})")
                state["bad_evals"] = 0 if improved else state["bad_evals"] + 1
                record("eval", step=s, epoch=state["epoch"], train_seconds=state["train_seconds"],
                       val_loss=val_loss, bleu=bleu, chrf=chrf, best=state["best_step"] == s,
                       bad_evals=state["bad_evals"], eval_seconds=time.perf_counter() - t_eval)
                if patience and state["bad_evals"] >= patience:
                    stop = True
                    log(f"Early stop at step {s}: no val loss improvement in "
                        f"{patience} evaluations (best {state['best_val_loss']:.4f} "
                        f"at step {state['best_step']})")
            if ctx:     # every rank stops together (rank 0 decides)
                from houssem_torch.backends.cuda import driver as drv
                flag = drv.from_numpy(np.array([1.0 if stop else 0.0], np.float32))
                ctx.broadcast(flag)
                stop = bool(flag.numpy()[0])
            if stop:
                state["stopped_early"] = True
                if main:
                    save()
                if ctx:
                    ctx.barrier()
                break
            t_mark = time.perf_counter()
        if s % save_every == 0 or s == max_steps:
            if main:
                save()
            if ctx:
                ctx.barrier()
            t_mark = time.perf_counter()

    if not main:
        return None
    engine.export(step, ckpt_dir / "final_model.npz", extra={"step": state["step"]})
    for name in ("best", "final"):
        model_file = ckpt_dir / f"{name}_model.npz"
        if model_file.exists():
            md = engine.read_model(model_file)
            save_torch_checkpoint(md["weights"], cfg, tokenizer,
                                  ckpt_dir / f"houssem_{name}.pt",
                                  step=(md["extra"] or {}).get("step"),
                                  val_loss=(md["extra"] or {}).get("val_loss"),
                                  val_bleu=(md["extra"] or {}).get("val_bleu"))
    summary = {
        "config": str(config_path), "seed": cfg["seed"], "engine": "houssem_torch",
        "gpus": world, "parameters": n_params, "steps": state["step"],
        "epochs": state["epoch"], "train_seconds": state["train_seconds"],
        "steps_per_second": state["step"] / max(state["train_seconds"], 1e-9),
        "tgt_tokens_per_second": state["tgt_tokens"] / max(state["train_seconds"], 1e-9),
        "stopped_early": state["stopped_early"],
        "train_seconds_to_best": state["train_seconds_to_best"],
        "best_step": state["best_step"], "best_val_loss": state["best_val_loss"],
        "best_val_bleu_greedy_unrestricted": state["best_val_bleu"],
        "buckets": contract["batches"], "history": state["history"],
        "wall_seconds": time.time() - t_wall0, "build_seconds": build_seconds,
        "engine_memory_mb": step.memory_bytes() / 2 ** 20,
    }
    record("end", **{k: v for k, v in summary.items() if k not in ("history", "buckets")})
    metrics.close()
    (ckpt_dir / "train_summary_houssem.json").write_text(json.dumps(summary, indent=2),
                                                         encoding="utf-8")
    log(f"Done: {state['step']} steps{' (stopped early)' if state['stopped_early'] else ''}, {state['train_seconds'] / 60:.1f} min training, "
        f"best val loss {state['best_val_loss']:.4f} at step {state['best_step']} -> "
        f"{ckpt_dir}")
    return summary


def main():
    ap = argparse.ArgumentParser(description="Train a config on houssem_torch's GPU engine.")
    ap.add_argument("config", nargs="?", default="configs/thin_slice.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--checkpoint-dir", default=None,
                    help="default: checkpoints/<config>_houssem[_seed<N>]")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the newest houssem_step<N>.npz in the checkpoint dir")
    ap.add_argument("--gpus", type=int, default=1, help="data-parallel GPUs (1 or 2)")
    ap.add_argument("--quiet", action="store_true",
                    help="one line per evaluation (no per-step lines or sample translations)")
    ap.add_argument("--patience", type=int, default=None,
                    help="early stopping: evaluations without improvement (0 = off; "
                         "default: training.early_stopping_patience)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    overrides = dict(seed=a.seed, max_steps=a.max_steps, checkpoint_dir=a.checkpoint_dir,
                     patience=a.patience)
    if a.gpus > 1:
        from houssem_torch.backends.cuda import distributed
        distributed.launch(worker, a.config, overrides, a.resume, a.quiet, nprocs=a.gpus)
    else:
        worker(None, a.config, overrides, a.resume, a.quiet)


if __name__ == "__main__":
    main()
