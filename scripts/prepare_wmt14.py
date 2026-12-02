"""Build everything configs/wmt14.yaml needs, once, and pack it for reuse.

    python scripts/prepare_wmt14.py --archive /kaggle/working/wmt14_prep.tar.gz
    python scripts/prepare_wmt14.py --from-archive /kaggle/input/.../wmt14_prep.tar.gz

Steps (each skipped when its output already exists):
  1. raw:   a random sample of WMT14 fr-en train pairs from Hugging Face
            (`wmt/wmt14`, ~40M pairs; random over the whole corpus, which is
            several corpora glued together) + newstest2013 (val) and
            newstest2014 (test) -> data/raw/wmt14
  2. clean: scripts/clean_data.py --max-pairs 200000 -> data/clean/wmt14
            (normalize, length / ratio / copy filters, de-duplicate;
            val/test copied unchanged)
  3. vocab: scripts/train_own_bpe.py, 8k joint BPE fitted to vocab_threshold
            10 -> data/vocab/own_bpe_8k_wmt.json (the paths configs/wmt14.yaml
            names)
  4. pack:  data/clean/wmt14 + the vocab -> --archive (tar.gz, ~25 MB), so a
            later session restores it with --from-archive in seconds instead
            of downloading and cleaning again.
"""
import argparse
import os
import random
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = Path("data/raw/wmt14")
CLEAN = Path("data/clean/wmt14")
VOCAB = Path("data/vocab/own_bpe_8k_wmt.json")


def run(*args):
    print("$", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def download_raw(n_pairs, seed):
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    from datasets import load_dataset
    ds = load_dataset("wmt/wmt14", "fr-en")
    print(ds, flush=True)
    raw = ROOT / RAW
    raw.mkdir(parents=True, exist_ok=True)

    def write(split, rows):
        with open(raw / f"{split}.fr", "w", encoding="utf-8") as f, \
             open(raw / f"{split}.en", "w", encoding="utf-8") as e:
            for r in rows:
                t = r["translation"]
                f.write(" ".join(t["fr"].split()) + "\n")
                e.write(" ".join(t["en"].split()) + "\n")

    idx = sorted(random.Random(seed).sample(range(len(ds["train"])), n_pairs))
    write("train", ds["train"].select(idx))
    write("val", ds["validation"])
    write("test", ds["test"])
    del ds
    shutil.rmtree(os.environ["HF_HOME"], ignore_errors=True)   # several GB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", type=int, default=200_000, help="cleaned training pairs")
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--vocab-threshold", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--archive", default=None, help="write the prepared data here (tar.gz)")
    ap.add_argument("--from-archive", default=None, help="restore a --archive and stop")
    a = ap.parse_args()

    if a.from_archive:
        with tarfile.open(a.from_archive) as t:
            t.extractall(ROOT)
        print(f"restored {a.from_archive}")
    if not (ROOT / RAW / "train.fr").exists() and not (ROOT / CLEAN / "train.fr").exists():
        # Oversample: cleaning drops some pairs (and clean_data samples 1.3x itself).
        download_raw(int(a.pairs * 1.6), a.seed)
    if not (ROOT / CLEAN / "train.fr").exists():
        run("scripts/clean_data.py", "--src-dir", RAW, "--out-dir", CLEAN,
            "--max-pairs", a.pairs, "--seed", a.seed)
    if not (ROOT / VOCAB).exists():
        run("scripts/train_own_bpe.py", "--data-dir", CLEAN, "--out", VOCAB,
            "--vocab-size", a.vocab_size, "--sample-size", a.pairs,
            "--vocab-threshold", a.vocab_threshold, "--seed", a.seed)
    for p in (CLEAN / "train.fr", CLEAN / "val.fr", CLEAN / "test.fr", VOCAB):
        if not (ROOT / p).exists():
            sys.exit(f"missing {p}")
    n = sum(1 for _ in open(ROOT / CLEAN / "train.fr", encoding="utf-8"))
    print(f"ready: {n:,} train pairs in {CLEAN}, vocab {VOCAB}")
    if a.archive and not a.from_archive:
        with tarfile.open(a.archive, "w:gz") as t:
            t.add(ROOT / CLEAN, arcname=str(CLEAN))
            t.add(ROOT / VOCAB, arcname=str(VOCAB))
        print(f"packed -> {a.archive} ({Path(a.archive).stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
