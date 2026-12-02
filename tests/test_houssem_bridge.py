"""The bridge to houssem_torch's GPU engine (src/houssem), checked on CPU.

The decisive test: houssem_torch's CPU Transformer built from our contract
and our PyTorch model loaded through convert.py compute the same logits and
the same label-smoothed loss for the same weights. Skipped if houssem_torch
is not importable (clone it next to this repo and put it on PYTHONPATH).
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

ht = pytest.importorskip("houssem_torch")

from houssem_torch.contract import Contract  # noqa: E402
from houssem_torch.models import Transformer as HTransformer  # noqa: E402

from src.houssem.batches import BucketBatcher  # noqa: E402
from src.houssem.contract import bucket_lengths, make_contract  # noqa: E402
from src.houssem.convert import torch_state_dict  # noqa: E402
from src.model.transformer import build_model  # noqa: E402
from src.training.loss import LabelSmoothedCrossEntropy  # noqa: E402


class FakeTokenizer:
    vocab_size, pad_id, bos_id, eos_id = 64, 0, 1, 2


def cfg(**training):
    t = {"label_smoothing": 0.1, "fp16": True, "grad_clip": 1.0,
         "batch_size": 4, **training}
    return {"seed": 7,
            "data": {"max_tokens": 30},
            "model": {"d_model": 32, "n_heads": 2, "n_encoder_layers": 2,
                      "n_decoder_layers": 2, "d_ff": 64, "dropout": 0.0,
                      "max_seq_len": 32, "shared_vocab": True},
            "training": t}


def test_contract_maps_our_architecture():
    c = make_contract(cfg(), FakeTokenizer())
    parsed = Contract.from_dict(c)                 # houssem_torch accepts it
    m = parsed.model
    assert (m.norm_position, m.attention_bias, m.label_smoothing_mode,
            m.embedding_padding_idx) == ("pre", False, "non_target", True)
    assert parsed.weight_decay == 0.0 and parsed.max_grad_norm == 1.0
    assert parsed.betas == (0.9, 0.98) and parsed.eps == 1e-9
    assert c["batches"] == [[4, 16, 16], [4, 24, 24], [4, 30, 30]]


def test_token_batching_rows_and_unused_buckets():
    c = cfg(batching="tokens", batch_tokens=512)
    shapes = make_contract(c, FakeTokenizer(), lengths=[(10, 9), (20, 22)])["batches"]
    assert shapes == [[32, 16, 16], [16, 24, 24]]      # no pair needs 30
    assert bucket_lengths(100) == [16, 24, 32, 48, 64, 100]


def test_post_ln_and_untied_are_rejected():
    c = cfg()
    c["model"]["norm_position"] = "post"
    with pytest.raises(ValueError, match="Pre-LN"):
        make_contract(c, FakeTokenizer())
    c = cfg()
    c["model"]["shared_vocab"] = False
    with pytest.raises(ValueError, match="shared_vocab"):
        make_contract(c, FakeTokenizer())


def random_batch(rng, B=3, S=9, T=7, V=64):
    src = rng.integers(3, V, (B, S))
    tgt = rng.integers(3, V, (B, T + 1))
    src[0, 5:] = 0
    tgt[1, 4:] = 0
    tgt[:, 0] = 1
    return src, tgt[:, :-1], tgt[:, 1:]


def test_converted_weights_compute_the_same_model():
    c = cfg()
    contract = Contract.from_dict(make_contract(c, FakeTokenizer()))
    ht.manual_seed(3)
    hmodel = HTransformer(contract.model)
    weights = hmodel.state_dict()
    tmodel = build_model(c["model"], FakeTokenizer.vocab_size, 0, dropout=0.0)
    tmodel.load_state_dict(torch_state_dict(weights, c, FakeTokenizer.vocab_size, 0))
    tmodel.eval()
    hmodel.eval()

    src, tgt_in, tgt_out = random_batch(np.random.default_rng(0))
    h_logits = hmodel(src, tgt_in).numpy()
    with torch.no_grad():
        t_logits = tmodel(torch.from_numpy(src), torch.from_numpy(tgt_in)).numpy()
    h_logits = h_logits.reshape(t_logits.shape)
    mask = tgt_out != 0            # padded positions differ (masked anyway)
    np.testing.assert_allclose(h_logits[mask], t_logits[mask], rtol=1e-4, atol=1e-4)

    h_loss = float(hmodel.loss(src, tgt_in, tgt_out).numpy())
    crit = LabelSmoothedCrossEntropy(FakeTokenizer.vocab_size, 0.1, 0)
    with torch.no_grad():
        t_loss = float(crit(torch.from_numpy(t_logits).reshape(-1, 64),
                            torch.from_numpy(tgt_out).reshape(-1)))
    assert h_loss == pytest.approx(t_loss, rel=1e-5)


class FakeDataset:
    """Pairs with <s> ... </s> like Multi30KDataset."""
    def __init__(self, lengths):
        self.lengths = lengths
        rng = np.random.default_rng(0)
        self.pairs = [(np.r_[1, rng.integers(3, 64, s - 2), 2],
                       np.r_[1, rng.integers(3, 64, t - 2), 2]) for s, t in lengths]

    def __getitem__(self, i):
        s, t = self.pairs[i]
        return torch.from_numpy(s), torch.from_numpy(t)


def test_bucket_batches_are_exact_and_deterministic():
    rng = np.random.default_rng(1)
    lengths = [(int(a), int(b)) for a, b in rng.integers(4, 31, (50, 2))]
    ds = FakeDataset(lengths)
    shapes = make_contract(cfg(), FakeTokenizer(), lengths=lengths)["batches"]
    bb = BucketBatcher(ds, shapes, 0, seed=7)
    plan = bb.epoch_plan(3)
    assert [(b, list(i)) for b, i in plan] == [(b, list(i)) for b, i in bb.epoch_plan(3)]
    assert [list(i) for _, i in plan] != [list(i) for _, i in bb.epoch_plan(4)]
    assert len(plan) == len(bb)
    for b, idx in plan:
        src, tgt_in, tgt_out = bb.arrays(b, idx)
        assert src.shape == tgt_in.shape == tuple(shapes[b][:2])
        for r, i in enumerate(idx):
            s, t = ds.pairs[i]
            assert list(src[r, :len(s)]) == list(s) and not src[r, len(s):].any()
            assert list(tgt_in[r, :len(t) - 1]) == list(t[:-1])
            assert list(tgt_out[r, :len(t) - 1]) == list(t[1:])
        assert not src[len(idx):].any() and not tgt_out[len(idx):].any()
    every = sorted(int(i) for _, idx in plan for i in idx)
    assert every == list(range(len(lengths)))      # every pair, every epoch
    seen = sorted(int(i) for _, idx in bb.all_batches() for i in idx)
    assert seen == list(range(len(lengths)))


def _gpu():
    try:
        from houssem_torch.backends.cuda import driver
        return driver.is_available()
    except Exception:
        return False


@pytest.mark.skipif(not _gpu(), reason="needs CuPy and a CUDA GPU")
def test_empty_padding_rows_change_nothing_on_the_engine():
    """Batches are filled up with all-padding rows: the engine must give the
    same loss and gradients as for the real rows alone (and no NaN)."""
    from houssem_torch.backends.cuda import engine
    c = cfg()
    c["model"]["n_heads"] = 1                       # head size 32
    lengths = [(10, 9), (12, 11), (8, 7)]
    ds = FakeDataset(lengths)
    contract = make_contract(c, FakeTokenizer(), lengths=lengths)
    padded = BucketBatcher(ds, contract["batches"], 0, seed=7)      # 4 rows
    exact_c = dict(contract, batches=[[3, 16, 16]])
    exact = BucketBatcher(ds, exact_c["batches"], 0, seed=7)        # 3 rows
    a = engine.build(contract)
    b = engine.build(exact_c)
    b.load_state_dict(a.state_dict())
    a.forward_backward(*padded.arrays(0, [0, 1, 2]))
    b.forward_backward(*exact.arrays(0, [0, 1, 2]))
    assert np.isfinite(a.last_loss())
    assert a.last_loss() == pytest.approx(b.last_loss(), rel=2e-3)
    ga, gb = a.gradients(), b.gradients()
    for k in gb:
        assert np.all(np.isfinite(ga[k])), k
        scale = np.abs(gb[k]).max() + 1e-12
        np.testing.assert_allclose(ga[k], gb[k], rtol=0, atol=3e-3 * scale, err_msg=k)
