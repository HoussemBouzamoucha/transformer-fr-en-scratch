"""This project's config + tokenizer -> a houssem_torch engine contract.

The contract is the only thing the engine sees: model sizes, the batch
shapes we will send, precision and optimizer settings. Everything here maps
our architecture onto houssem_torch's TransformerConfig exactly:

    ours                                   houssem_torch
    Pre-LN + final LayerNorm per stack     norm_position "pre"
    W_q / W_k / W_v / W_o without bias     attention_bias False
    FFN Linear-ReLU-Dropout-Linear         relu, ffn_dropout
    three-way tied embedding, padding 0    one table, embedding_padding_idx
    label smoothing eps/(V-2), pad 0       label_smoothing_mode "non_target"
    Adam (0.9, 0.98, 1e-9), no decay       AdamW weight_decay 0 (= Adam)
    grad_clip                              max_grad_norm
"""
from src.model.transformer import ARCH_DEFAULTS

# Bucket lengths (source tokens incl. <s> </s>; the target side uses the same
# width). Longer ones are dropped near the cap so we don't compile a bucket
# that is barely shorter than the longest one.
_LENGTHS = (16, 24, 32, 48, 64, 96, 128, 192, 256)


def model_block(cfg: dict, tokenizer) -> dict:
    """houssem_torch TransformerConfig fields for our `model:` block."""
    m = {**ARCH_DEFAULTS, **cfg["model"]}
    if m["norm_position"] != "pre":
        raise ValueError("houssem_torch's GPU engine runs Pre-LN models only; "
                         f"this config has norm_position={m['norm_position']!r}")
    if not m["shared_vocab"]:
        raise ValueError("houssem_torch ties one embedding table three ways; "
                         "shared_vocab: false is not supported")
    if m["pos_encoding"] != "sinusoidal":
        raise ValueError(f"pos_encoding {m['pos_encoding']!r} is not supported")
    return {
        "vocab_size": tokenizer.vocab_size,
        "d_model": m["d_model"],
        "n_heads": m["n_heads"],
        "d_ff": m["d_ff"],
        "n_encoder_layers": m["n_encoder_layers"],
        "n_decoder_layers": m["n_decoder_layers"],
        "dropout": m["dropout"],
        "max_len": m["max_seq_len"],
        "activation": "relu",
        "label_smoothing": cfg["training"]["label_smoothing"],
        "pad_id": tokenizer.pad_id,
        "bos_id": tokenizer.bos_id,
        "eos_id": tokenizer.eos_id,
        "norm_position": "pre",
        "attention_bias": False,
        "ffn_dropout": m["ffn_dropout"],
        "label_smoothing_mode": "non_target",
        "embedding_init": "xavier",
        "embedding_padding_idx": True,
    }


def bucket_lengths(max_len: int) -> list:
    """Bucket widths up to max_len (always included)."""
    out = [L for L in _LENGTHS if L <= 0.85 * max_len]
    return out + [max_len]


def pair_width(src_len: int, tgt_len: int) -> int:
    """Width a pair needs: its source (with <s> </s>) or its target input /
    output (target with <s> </s>, minus one token)."""
    return max(src_len, tgt_len - 1)


def batch_shapes(cfg: dict, lengths=None) -> list:
    """[rows, width, width] per bucket.

    training.batching "tokens": rows = batch_tokens // width (a multiple of
    8), so every batch holds about batch_tokens tokens per side, like
    TokenBatchSampler. "sentences" (the default): batch_size rows each.
    lengths: the training pairs' (src, tgt) lengths; buckets no pair falls
    into are left out (no kernels compiled for them)."""
    t = cfg["training"]
    max_len = cfg["data"]["max_tokens"]
    widths = bucket_lengths(max_len)
    if lengths is not None:
        used = {next(w for w in widths if w >= pair_width(s, g))
                for s, g in lengths}
        widths = [w for w in widths if w in used]
    shapes = []
    for w in widths:
        if t.get("batching", "sentences") == "tokens":
            rows = max(8, t["batch_tokens"] // w // 8 * 8)
        else:
            rows = t.get("batch_size", 128)
        shapes.append([rows, w, w])
    return shapes


def make_contract(cfg: dict, tokenizer, lengths=None) -> dict:
    """The houssem_torch contract (a JSON-ready dict) for a config."""
    t = cfg["training"]
    model = model_block(cfg, tokenizer)
    if cfg["data"]["max_tokens"] > model["max_len"]:
        raise ValueError(f"data.max_tokens {cfg['data']['max_tokens']} exceeds "
                         f"model.max_seq_len {model['max_len']}")
    return {
        "format": "houssem_torch.contract",
        "version": 1,
        "model": model,
        "batches": batch_shapes(cfg, lengths),
        "precision": "fp16" if t.get("fp16", True) else "fp32",
        "optimizer": {"betas": [0.9, 0.98], "eps": 1e-9, "weight_decay": 0.0,
                      "max_grad_norm": t.get("grad_clip")},
        "loss_scale": {"init": 65536, "growth_interval": 2000},
        "seed": cfg["seed"],
    }
