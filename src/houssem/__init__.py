"""Training this project's model on houssem_torch's GPU engine.

The project keeps everything it owns (configs, tokenizer, data, schedule,
evaluation); houssem_torch only computes. They meet at one JSON contract:

    contract.py  config + tokenizer -> houssem_torch contract (model sizes,
                 length buckets, precision, optimizer)
    batches.py   pairs -> exactly-shaped length-bucket batches, a pure
                 function of (seed, epoch) so a resumed run sees the same data
    convert.py   houssem_torch weights -> this project's PyTorch state_dict,
                 so evaluate.py / Translator (beam search, English-only
                 output) work on an engine-trained model

Training script: src/training/train_houssem.py.
"""
