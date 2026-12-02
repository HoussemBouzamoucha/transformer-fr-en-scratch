"""houssem_torch weights -> this project's PyTorch model.

houssem_torch stores Linear weights as (in, out) and fuses projections
(w_qkv = [W_q | W_k | W_v] column blocks, heads contiguous inside each, the
same head split as our split_heads); PyTorch stores (out, in). Everything
else maps one to one. The result loads with strict=True into
build_model(cfg["model"], ...), so evaluate.py and Translator (beam search,
English-only output) run on an engine-trained model.
"""
from pathlib import Path

import numpy as np
import torch

from src.model.transformer import build_model


def _t(a):
    return torch.from_numpy(np.ascontiguousarray(np.asarray(a, np.float32)))


def torch_state_dict(weights: dict, cfg: dict, vocab_size: int, pad_id: int) -> dict:
    """Our state_dict (all keys, including the position-encoding buffers)
    from houssem_torch's {name: array}."""
    model = build_model(cfg["model"], vocab_size, pad_id, dropout=0.0)
    state = model.state_dict()
    d = cfg["model"]["d_model"]
    w = weights
    out = {}

    def put(key, value):
        if key not in state:
            raise KeyError(f"{key} is not in the PyTorch model")
        if tuple(value.shape) != tuple(state[key].shape):
            raise ValueError(f"{key}: shape {tuple(value.shape)}, the model "
                             f"needs {tuple(state[key].shape)}")
        out[key] = value

    emb = _t(w["embedding.weight"])
    for key in ("encoder.embeddings.token.embedding.weight",
                "decoder.embeddings.token.embedding.weight",
                "output_projection.weight"):
        put(key, emb)

    def ffn(ours, theirs):
        put(f"{ours}.ff.net.0.weight", _t(w[f"{theirs}.ffn.up.weight"]).T)
        put(f"{ours}.ff.net.0.bias", _t(w[f"{theirs}.ffn.up.bias"]))
        put(f"{ours}.ff.net.3.weight", _t(w[f"{theirs}.ffn.down.weight"]).T)
        put(f"{ours}.ff.net.3.bias", _t(w[f"{theirs}.ffn.down.bias"]))

    def norm(ours, theirs):
        put(f"{ours}.weight", _t(w[f"{theirs}.weight"]))
        put(f"{ours}.bias", _t(w[f"{theirs}.bias"]))

    def self_attn(ours, theirs):
        qkv = _t(w[f"{theirs}.w_qkv.weight"])
        for k, name in enumerate(("W_q", "W_k", "W_v")):
            put(f"{ours}.{name}.weight", qkv[:, k * d:(k + 1) * d].T)
        put(f"{ours}.W_o.weight", _t(w[f"{theirs}.w_o.weight"]).T)

    for i in range(cfg["model"]["n_encoder_layers"]):
        o, t = f"encoder.layers.{i}", f"encoder.{i}"
        self_attn(f"{o}.self_attn", f"{t}.self_attn")
        norm(f"{o}.norm1", f"{t}.norm_attn")
        norm(f"{o}.norm2", f"{t}.norm_ffn")
        ffn(o, t)
    for i in range(cfg["model"]["n_decoder_layers"]):
        o, t = f"decoder.layers.{i}", f"decoder.{i}"
        self_attn(f"{o}.self_attn", f"{t}.self_attn")
        put(f"{o}.cross_attn.W_q.weight", _t(w[f"{t}.cross_attn.w_q.weight"]).T)
        kv = _t(w[f"{t}.cross_attn.w_kv.weight"])
        put(f"{o}.cross_attn.W_k.weight", kv[:, :d].T)
        put(f"{o}.cross_attn.W_v.weight", kv[:, d:].T)
        put(f"{o}.cross_attn.W_o.weight", _t(w[f"{t}.cross_attn.w_o.weight"]).T)
        norm(f"{o}.norm1", f"{t}.norm_self")
        norm(f"{o}.norm2", f"{t}.norm_cross")
        norm(f"{o}.norm3", f"{t}.norm_ffn")
        ffn(o, t)
    norm("encoder.norm", "encoder_norm")
    norm("decoder.norm", "decoder_norm")

    missing = sorted(k for k in state if k not in out and not k.endswith(".pe"))
    if missing:
        raise ValueError(f"no houssem_torch weight for {missing[:5]}")
    for k in state:
        if k.endswith(".pe"):
            out[k] = state[k]            # fixed sinusoids, not trained
    return {k: v.contiguous() for k, v in out.items()}


def save_torch_checkpoint(weights: dict, cfg: dict, tokenizer, path, **extra) -> Path:
    """A checkpoint evaluate.py / Translator load like our own best.pt."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state": torch_state_dict(weights, cfg, tokenizer.vocab_size,
                                               tokenizer.pad_id),
               "config": cfg, "tokenizer": tokenizer.fingerprint(),
               "trained_with": "houssem_torch", **extra}
    torch.save(payload, path)
    return path
