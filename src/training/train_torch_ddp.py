"""Train a config's model with PyTorch on one or two GPUs (DDP), set up exactly
like src/training/train_houssem.py, so the two differ only in the engine.

    python src/training/train_torch_ddp.py configs/wmt14.yaml --gpus 2 --quiet
    python src/training/train_torch_ddp.py configs/wmt14.yaml --gpus 2 --quiet --resume

Shared with train_houssem.py (same functions, not copies):
  data, tokenizer, length-bucket batches (BucketBatcher: same buckets, same
  per-epoch order from the seed), batches per optimizer step and their split
  over the GPUs (group[rank::world]), the loss normaliser (target tokens of the
  whole step, all GPUs), LR schedule (lr_at(step) set before each update), Adam
  (betas 0.9/0.98, eps 1e-9, no weight decay), gradient clipping on the global
  gradient, fp16 with a dynamic loss scale (init 65536, growth every 2000
  steps), evaluation (same val batches for the loss; greedy BLEU on the first
  bleu_sentences lines without the English-only restriction, like the engine's),
  early stopping (training.early_stopping_patience), timing (train_seconds
  leaves out evaluation and checkpoint saving), log lines and metrics.jsonl.
Differences that remain: the model is our PyTorch Transformer (eager, autocast
fp16), gradients are averaged with DDP (NCCL, fp32 buckets overlapped with the
backward pass), and the all-padding filler rows of a bucket's last batch are
dropped before the forward pass (they add nothing, and fully masked attention
rows give NaN in PyTorch).

Outputs in <checkpoint_dir> (default checkpoints/<config>_torch_ddp):
  best.pt, final.pt               our checkpoint format (python evaluate.py --checkpoint ...)
  last.pt                         resumable state (weights, Adam, scaler, counters), every save_every_steps
  train_summary_torch_ddp.json    steps, time, tokens/s, best val loss / BLEU, history
  metrics.jsonl                   per logging.log_every steps / eval / save, as train_houssem.py
"""
import argparse
from contextlib import nullcontext
import datetime
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

from src.houssem.batches import BucketBatcher  # noqa: E402
from src.houssem.contract import make_contract  # noqa: E402
from src.training.train_houssem import load_data, lr_schedule, resolve_config  # noqa: E402


def worker(rank, world, config_path, overrides, resume, quiet, port):
    from torch.nn.parallel import DistributedDataParallel as DDP
    from src.eval.metrics import evaluate_bleu
    from src.model.transformer import build_model
    from src.training.loss import LabelSmoothedCrossEntropy

    if world > 1:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", str(port))
        dist.init_process_group("nccl", rank=rank, world_size=world,
                                timeout=datetime.timedelta(hours=2))
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    main = rank == 0
    log = print if main else (lambda *a, **k: None)

    cfg = resolve_config(config_path, **overrides)
    if not overrides.get("checkpoint_dir"):
        cfg["training"]["checkpoint_dir"] = f"checkpoints/{Path(config_path).stem}_torch_ddp"
    t, lcfg, m = cfg["training"], cfg.get("logging", {}), cfg["model"]
    ckpt_dir = Path(t["checkpoint_dir"])
    tokenizer, data_dir, train_set, val_set = load_data(cfg)
    contract = make_contract(cfg, tokenizer,
                             lengths=list(train_set.lengths) + list(val_set.lengths))
    pad, vocab = tokenizer.pad_id, tokenizer.vocab_size
    train_b = BucketBatcher(train_set, contract["batches"], pad, cfg["seed"])
    val_b = BucketBatcher(val_set, contract["batches"], pad, cfg["seed"])
    if main:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    t_build = time.perf_counter()
    torch.manual_seed(cfg["seed"])                    # same initial weights on every rank
    model = build_model(m, vocab, pad).to(device)
    net = DDP(model, device_ids=[rank], gradient_as_bucket_view=True,
                                broadcast_buffers=False) if world > 1 else model
    criterion = LabelSmoothedCrossEntropy(vocab, t["label_smoothing"], pad)
    opt_cfg = contract["optimizer"]
    optimizer = torch.optim.Adam(model.parameters(), betas=tuple(opt_cfg["betas"]),
                                 eps=opt_cfg["eps"], weight_decay=opt_cfg["weight_decay"])
    use_amp = contract["precision"] == "fp16"
    scaler = torch.amp.GradScaler("cuda", init_scale=contract["loss_scale"]["init"],
                                  growth_interval=contract["loss_scale"]["growth_interval"],
                                  enabled=use_amp)
    grad_clip = opt_cfg["max_grad_norm"]
    build_seconds = time.perf_counter() - t_build
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"Parameters: {n_params:,} | {world} GPU(s) PyTorch DDP | buckets {contract['batches']} | "
        f"{len(train_b)} batches/epoch")

    accum = t.get("accum_steps", 1)
    per_step = accum * world
    lr_at = lr_schedule(cfg)
    max_steps = t["max_steps"]
    save_every = t.get("save_every_steps") or 1000
    eval_every = lcfg.get("eval_every_steps") or lcfg.get("eval_every") or 1000
    record_every = lcfg.get("log_every", 100)
    log_every = eval_every if quiet else record_every
    bleu_n = lcfg.get("bleu_sentences", 500)
    patience = t.get("early_stopping_patience") or 0
    min_delta = t.get("early_stopping_min_delta", 0.0)
    if patience:
        log(f"Early stopping: after {patience} evaluations (every {eval_every} steps) "
            f"without val loss improving by more than {min_delta}")

    state = {"step": 0, "epoch": 1, "pos": 0, "best_val_loss": float("inf"),
             "best_val_bleu": None, "best_step": None, "tgt_tokens": 0,
             "train_seconds": 0.0, "train_seconds_to_best": None,
             "bad_evals": 0, "stopped_early": False, "history": []}
    last_path = ckpt_dir / "last.pt"
    if resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state"])
        optimizer.load_state_dict(ck["optimizer_state"])
        scaler.load_state_dict(ck["scaler_state"])
        state.update(ck["train_state"])
        log(f"Resumed from {last_path}: step {state['step']}, epoch {state['epoch']}, "
            f"{state['pos']} batches into it")
    elif resume:
        log(f"No {last_path} yet: starting from scratch")
    torch.manual_seed(cfg["seed"] * 1000 + rank + state["step"])   # dropout stream per rank

    metrics = open(ckpt_dir / "metrics.jsonl", "a", encoding="utf-8") if main else None
    t_wall0 = time.time()

    def record(kind, **fields):
        if metrics is None:
            return
        now = time.time()
        metrics.write(json.dumps({"kind": kind, "time": round(now, 3),
                                  "wall_seconds": round(now - t_wall0, 3), **fields}) + "\n")
        metrics.flush()

    record("start", engine="pytorch_ddp", gpus=world, step=state["step"], parameters=n_params,
           build_seconds=build_seconds, torch=torch.__version__,
           gpu=torch.cuda.get_device_name(rank), buckets=contract["batches"])

    val_src = [l.strip() for l in open(Path(data_dir) / "val.fr", encoding="utf-8")][:bleu_n]
    val_ref = [l.strip() for l in open(Path(data_dir) / "val.en", encoding="utf-8")][:bleu_n]

    def tensors(arrays):
        keep = (arrays[0] != pad).any(axis=1)          # drop all-padding filler rows
        return [torch.from_numpy(a[keep].astype(np.int64)).to(device, non_blocking=True)
                for a in arrays]

    @torch.no_grad()
    def evaluate():
        model.eval()
        total = torch.zeros((), device=device)
        count = 0
        for b, idx in val_b.all_batches():
            src, tgt_in, tgt_out = tensors(val_b.arrays(b, idx))
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(src, tgt_in)
                loss = criterion(logits.reshape(-1, vocab), tgt_out.reshape(-1))
            n = int((tgt_out != pad).sum())
            total += loss.float() * n
            count += n
        val_loss = float(total) / max(count, 1)
        bleu = chrf = None
        if bleu_n:
            res = evaluate_bleu(model, tokenizer, val_src, val_ref, device,
                                max_len=m["max_seq_len"] - 2, max_src_len=m["max_seq_len"],
                                restrict_output=False)
            bleu, chrf = res["bleu"], res["chrf"]
            for s, h, r in ([] if quiet else list(zip(val_src, res["hypotheses"], val_ref))[:2]):
                log(f"    FR  {s}\n    OUT {h}\n    REF {r}")
        model.train()
        return val_loss, bleu, chrf

    def payload(**extra):
        return {"epoch": state["epoch"], "step": state["step"], "model_state": model.state_dict(),
                "config": cfg, "tokenizer": tokenizer.fingerprint(),
                "trained_with": f"pytorch_ddp_{world}gpu", **extra}

    def save():
        t_save = time.perf_counter()
        tmp = last_path.with_suffix(".tmp")
        torch.save(payload(optimizer_state=optimizer.state_dict(),
                           scaler_state=scaler.state_dict(), train_state=dict(state)), tmp)
        os.replace(tmp, last_path)
        record("save", step=state["step"], save_seconds=time.perf_counter() - t_save)

    def barrier():
        if world > 1:
            dist.barrier()

    plan_cache = {}

    def epoch_plan(e):
        if e not in plan_cache:
            plan_cache.clear()
            plan_cache[e] = train_b.epoch_plan(e)
        return plan_cache[e]

    model.train()
    run_loss = torch.zeros((), device=device)      # loss summed over sampled steps (this rank's batch)
    run_n = 0
    sample = max(1, record_every // 10)
    gnorm = torch.zeros((), device=device)
    mark = {k: state[k] for k in ("step", "train_seconds", "tgt_tokens")}
    torch.cuda.synchronize()
    t_mark = time.perf_counter()
    while state["step"] < max_steps:
        plan = epoch_plan(state["epoch"])
        if state["pos"] + per_step > len(plan):
            state["epoch"] += 1
            state["pos"] = 0
            continue
        group = plan[state["pos"]:state["pos"] + per_step]
        state["pos"] += per_step
        tokens = max(sum(int(train_set.lengths[int(i)][1]) - 1
                         for _, idx in group for i in idx), 1)
        mine = [train_b.arrays(b, idx) for b, idx in group[rank::world]]
        optimizer.zero_grad(set_to_none=True)
        for i, arrays in enumerate(mine):
            src, tgt_in, tgt_out = tensors(arrays)
            last = i == len(mine) - 1
            ctx = net.no_sync() if (world > 1 and not last) else nullcontext()
            with ctx:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = net(src, tgt_in)
                    loss = criterion(logits.reshape(-1, vocab), tgt_out.reshape(-1))
                n_local = (tgt_out != pad).sum()
                # DDP averages over ranks: scale so the update is the sum over all
                # ranks' tokens / the step's global token count, as in the engine.
                scaler.scale(loss * (n_local * world / tokens)).backward()
        state["step"] += 1
        s = state["step"]
        if grad_clip:
            scaler.unscale_(optimizer)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        for g in optimizer.param_groups:
            g["lr"] = lr_at(s)
        scaler.step(optimizer)
        scaler.update()
        state["tgt_tokens"] += tokens
        if s % sample == 0:
            run_loss += loss.detach().float()
            run_n += 1
        if s % record_every == 0 or s % log_every == 0:
            train_loss = float(run_loss) / max(run_n, 1)     # waits for the GPU
            gn, scale = float(gnorm), float(scaler.get_scale())
            now = time.perf_counter()
            state["train_seconds"] += now - t_mark
            d_steps = s - mark["step"]
            d_sec = max(state["train_seconds"] - mark["train_seconds"], 1e-9)
            d_tok = state["tgt_tokens"] - mark["tgt_tokens"]
            record("train", step=s, epoch=state["epoch"], train_seconds=state["train_seconds"],
                   interval_steps=d_steps, ms_per_step=1000 * d_sec / max(d_steps, 1),
                   tgt_tokens_per_second=d_tok / d_sec,
                   avg_tgt_tokens_per_second=state["tgt_tokens"] / max(state["train_seconds"], 1e-9),
                   tgt_tokens=state["tgt_tokens"], train_loss=train_loss, lr=lr_at(s),
                   grad_norm=gn, loss_scale=scale,
                   gpu_memory_mb=torch.cuda.memory_allocated(device) / 2 ** 20,
                   gpu_peak_memory_mb=torch.cuda.max_memory_allocated(device) / 2 ** 20)
            mark.update(step=s, train_seconds=state["train_seconds"], tgt_tokens=state["tgt_tokens"])
            if s % log_every == 0:
                log(f"step {s:6d} | epoch {state['epoch']} | lr {lr_at(s):.6f} | train loss "
                    f"{train_loss:.4f} | grad norm {gn:.3f} | "
                    f"loss scale {scale:.0f} | {1000 * d_sec / max(d_steps, 1):.1f} ms/step | "
                    f"{state['tgt_tokens'] / max(state['train_seconds'], 1e-9):,.0f} tgt tok/s")
            run_loss.zero_()
            run_n = 0
            t_mark = time.perf_counter()
        if s % eval_every == 0 or s == max_steps:
            torch.cuda.synchronize()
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
                    torch.save(payload(val_loss=val_loss, val_bleu=bleu), ckpt_dir / "best.pt")
                    if not quiet:
                        log(f"  -> best.pt (val loss {val_loss:.4f})")
                state["bad_evals"] = 0 if improved else state["bad_evals"] + 1
                record("eval", step=s, epoch=state["epoch"], train_seconds=state["train_seconds"],
                       val_loss=val_loss, bleu=bleu, chrf=chrf, best=state["best_step"] == s,
                       bad_evals=state["bad_evals"], eval_seconds=time.perf_counter() - t_eval)
                if patience and state["bad_evals"] >= patience:
                    stop = True
                    log(f"Early stop at step {s}: no val loss improvement in "
                        f"{patience} evaluations (best {state['best_val_loss']:.4f} "
                        f"at step {state['best_step']})")
            if world > 1:          # every rank stops together (rank 0 decides)
                flag = torch.tensor([1.0 if stop else 0.0], device=device)
                dist.broadcast(flag, 0)
                stop = bool(flag.item())
            if stop:
                state["stopped_early"] = True
                if main:
                    save()
                barrier()
                break
            t_mark = time.perf_counter()
        if s % save_every == 0 or s == max_steps:
            torch.cuda.synchronize()
            state["train_seconds"] += time.perf_counter() - t_mark
            if main:
                save()
            barrier()
            t_mark = time.perf_counter()

    if main:
        torch.save(payload(), ckpt_dir / "final.pt")
        summary = {
            "config": str(config_path), "seed": cfg["seed"], "engine": "pytorch_ddp",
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
            "peak_memory_mb": torch.cuda.max_memory_allocated(device) / 2 ** 20,
            "torch": torch.__version__,
        }
        record("end", **{k: v for k, v in summary.items() if k not in ("history", "buckets")})
        metrics.close()
        (ckpt_dir / "train_summary_torch_ddp.json").write_text(json.dumps(summary, indent=2),
                                                               encoding="utf-8")
        log(f"Done: {state['step']} steps{' (stopped early)' if state['stopped_early'] else ''}, "
            f"{state['train_seconds'] / 60:.1f} min training, "
            f"best val loss {state['best_val_loss']:.4f} at step {state['best_step']} -> {ckpt_dir}")
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


def _spawned(rank, world, *args):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    worker(rank, world, *args)


def main():
    ap = argparse.ArgumentParser(description="Train a config with PyTorch DDP, set up like train_houssem.py.")
    ap.add_argument("config", nargs="?", default="configs/thin_slice.yaml")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--checkpoint-dir", default=None,
                    help="default: checkpoints/<config>_torch_ddp")
    ap.add_argument("--resume", action="store_true", help="continue from <checkpoint-dir>/last.pt")
    ap.add_argument("--gpus", type=int, default=1, help="data-parallel GPUs")
    ap.add_argument("--quiet", action="store_true",
                    help="one line per evaluation (no per-step lines or sample translations)")
    ap.add_argument("--patience", type=int, default=None,
                    help="early stopping: evaluations without improvement (0 = off; "
                         "default: training.early_stopping_patience)")
    ap.add_argument("--port", type=int, default=29517, help="DDP rendezvous port")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    os.environ.setdefault("PYTHONUNBUFFERED", "1")
    overrides = dict(seed=a.seed, max_steps=a.max_steps, checkpoint_dir=a.checkpoint_dir,
                     patience=a.patience)
    if a.gpus > 1:
        import torch.multiprocessing as mp
        mp.spawn(_spawned, args=(a.gpus, a.config, overrides, a.resume, a.quiet, a.port),
                 nprocs=a.gpus, join=True)
    else:
        worker(0, 1, a.config, overrides, a.resume, a.quiet, a.port)


if __name__ == "__main__":
    main()
