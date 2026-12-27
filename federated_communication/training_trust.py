"""
Training trust: how much of each peer's delta goes into our next model.

Every node keeps a score ``alpha`` per peer; the aggregation weights are the softmax
of the scores. Each round, every delta that arrived is judged BEFORE it is used:

    signal_j = cosine_j + loss_weight * improvement_j
    alpha_j  = 0.98 * (alpha_j + beta * signal_j * w_j * (1 - w_j))

  cosine_j       in [-1, 1]: does the peer's update point the same way as ours?
  improvement_j  in [-1, 1]: does it lower the loss on rows no training step has seen?
                 L(theta) - L(theta + delta_j), where theta is the model the round started
                 from, divided by what our own delta achieves on the same rows:
                 1 = helps as much as our own training, 0 = no effect, < 0 = harmful.

If the loss cannot be measured, the signal is the cosine alone. A peer whose delta failed the
norm/sanity check is not aggregated and gets the lowest possible signal, -(1 + loss_weight).
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import re
import shutil

import torch

DECAY = 0.98
# Smallest loss change (as a share of the loss) that can count as full marks, so that noise
# is not blown up when our own delta barely improved anything.
MIN_SCALE = 0.01


# ------------------------------------------------------------------ scores and weights

def softmax_weights(alpha, nodes):
    """Aggregation weights over ``nodes`` only (the deltas that arrived); they sum to 1."""
    nodes = list(nodes)
    w = torch.softmax(torch.tensor([alpha[n] for n in nodes], dtype=torch.float64), dim=0)
    return {n: float(x) for n, x in zip(nodes, w)}


def cosine(mine, theirs):
    """Alignment of two deltas; 0 if they do not cover the same tensors or one is all zero."""
    if set(mine) != set(theirs) or any(mine[k].shape != theirs[k].shape for k in mine):
        return 0.0
    dot = a = b = 0.0
    for k, x in mine.items():
        x = x.float()
        y = theirs[k].to(x.device).float()
        dot, a, b = dot + float((x * y).sum()), a + float((x * x).sum()), b + float((y * y).sum())
    if not (math.isfinite(dot) and math.isfinite(a) and math.isfinite(b) and a > 0 and b > 0):
        return 0.0
    return max(-1.0, min(1.0, dot / (math.sqrt(a) * math.sqrt(b))))


def improvement(base_loss, peer_loss, own_loss):
    """Held-out loss drop from a peer's delta relative to our own delta's, in [-1, 1]."""
    if not math.isfinite(peer_loss):
        return -1.0  # the delta breaks the model
    own_drop = base_loss - own_loss if math.isfinite(own_loss) else 0.0
    return max(-1.0, min(1.0, (base_loss - peer_loss) / max(own_drop, MIN_SCALE * base_loss)))


def update_scores(alpha, weights, signals, beta):
    """In place. Only peers with evidence move; every score decays towards equal trust."""
    for j in alpha:
        if j in signals:
            alpha[j] += beta * signals[j] * weights[j] * (1.0 - weights[j])
        alpha[j] *= DECAY


# ------------------------------------------------------------------ held-out rows

def split_heldout(tokenized_dir, out_dir, n_rows):
    """Take ``n_rows`` rows (at most 10%) out of a tokenized dataset, once.

    Returns (directory to train on, held-out parquet file). The choice depends only on the
    data, so nodes that share a dataset hold out the same rows and none of them trains on them."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(tokenized_dir, "*.parquet")))
    rows = {f: pq.ParquetFile(f).metadata.num_rows for f in files}
    n = min(n_rows, sum(rows.values()) // 10)
    if n < 1:
        raise ValueError(f"too few rows in {tokenized_dir} to hold any out")
    train_dir, heldout, stamp = (os.path.join(out_dir, x) for x in ("train", "heldout.parquet", "source.json"))
    source = {"dir": os.path.abspath(tokenized_dir), "n_rows": n,
              "files": {os.path.basename(f): [r, os.path.getsize(f)] for f, r in rows.items()}}
    if os.path.exists(stamp):
        with open(stamp) as f:
            if json.load(f) == source:
                return train_dir, heldout

    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(train_dir)
    biggest = max(files, key=lambda f: (rows[f], f))
    table = pq.read_table(biggest)
    labels = table.column("labels")
    order = list(range(table.num_rows))
    random.Random(0).shuffle(order)
    picked = set()
    for i in order:
        if len(picked) == min(n, table.num_rows - 1):
            break
        if any(x != -100 for x in labels[i].as_py()[1:]):  # a row with nothing to predict has no loss
            picked.add(i)
    if not picked:
        raise ValueError(f"no row of {biggest} has anything to predict")
    pq.write_table(table.take(pa.array(sorted(picked))), heldout)
    rest = pa.array([i for i in range(table.num_rows) if i not in picked])
    pq.write_table(table.take(rest), os.path.join(train_dir, os.path.basename(biggest)))
    for f in os.listdir(tokenized_dir):
        src, dst = os.path.join(tokenized_dir, f), os.path.join(train_dir, f)
        if os.path.isfile(src) and src != biggest:
            try:
                os.link(src, dst)
            except OSError:
                shutil.copyfile(src, dst)
    with open(stamp, "w") as f:  # written last: a half-finished split is redone
        json.dump(source, f)
    return train_dir, heldout


# ------------------------------------------------------------------ held-out loss

def _norm(key):
    """Parameter name without wrapper prefixes and the PEFT adapter name."""
    return re.sub(r"(lora_[AB])\.[^.]+\.(weight)", r"\1.\2", re.sub(r"^(module\.|_orig_mod\.)+", "", key))


def _loss(model, batches):
    """Mean loss per predicted token."""
    total = count = 0.0
    with torch.no_grad():
        for b in batches:
            n = int((b["labels"][:, 1:] != -100).sum())
            total += float(model(**b).loss) * n
            count += n
    return total / count


def heldout_losses(model, base_sd, deltas, batches, lora):
    """(loss of the starting model, {node: loss after adding that node's delta to it}).

    LoRA: ``base_sd`` is the adapter the round started from; tensors it lacks start at 0,
    exactly as in aggregation. Full fine-tuning: ``model`` itself is the starting point."""
    params = {_norm(n): p for n, p in model.named_parameters() if not lora or "lora_" in n}
    base_sd = {_norm(k): v for k, v in base_sd.items()}
    deltas = {j: {_norm(k): v for k, v in d.items()} for j, d in deltas.items()}
    used = {k for d in deltas.values() for k in d if k in params}
    if not used or (lora and used != set(params)):
        raise RuntimeError(f"the deltas cover {len(used)} of the model's {len(params)} trainable tensors")
    start = {}
    for k in used:
        p = params[k]
        start[k] = (base_sd[k] if k in base_sd else torch.zeros_like(p) if lora else p.detach().clone()).float().cpu()

    def apply(delta):
        for k in used:
            v = start[k] + delta[k].float().cpu() if k in delta else start[k]
            params[k].data.copy_(v.to(params[k].dtype))

    apply({})
    base = _loss(model, batches)
    losses = {}
    for j, d in deltas.items():
        apply(d)
        losses[j] = _loss(model, batches)
    return base, losses


def load_batches(path, device, n_rows):
    """Rows of a parquet file (or of a directory of them) as single-row batches without padding."""
    import pyarrow.parquet as pq

    batches = []
    for f in sorted(glob.glob(os.path.join(path, "*.parquet"))) if os.path.isdir(path) else [path]:
        for part in pq.ParquetFile(f).iter_batches(batch_size=16):
            for r in part.to_pylist():
                if len(batches) == n_rows:
                    return batches
                end = sum(1 for x in r["attention_mask"] if x) if r.get("attention_mask") else len(r["input_ids"])
                if any(x != -100 for x in r["labels"][1:end]):
                    batches.append({k: torch.tensor([r[k][:end]], dtype=torch.long, device=device)
                                    for k in ("input_ids", "attention_mask", "labels", "position_ids") if r.get(k)})
    if not batches:
        raise ValueError(f"no usable held-out rows in {path}")
    return batches


def evaluate_deltas(config_path, heldout_path, base_sd, deltas, device, n_rows, lora):
    """Load the round's model the way the trainer does and measure every delta on the held-out rows."""
    from bhaskera.config import load_config
    from bhaskera.models.loader import build_model

    batches = load_batches(heldout_path, device, n_rows)
    model = None
    try:
        model, _ = build_model(load_config(config_path), torch.device(device))
        base, losses = heldout_losses(model.to(device).eval(), base_sd, deltas, batches, lora)
        if not (math.isfinite(base) and base > 0):
            raise RuntimeError(f"held-out loss of the starting model is {base}")
        return base, losses
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
