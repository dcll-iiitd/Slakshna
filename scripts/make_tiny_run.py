#!/usr/bin/env python3
"""Prepare a tiny training run: 3 steps on the longest examples, to test memory, speed and saving.

Reads the real settings and data, and writes data_il_pcsr/train_tiny.jsonl and data_il_pcsr/tiny.yaml.
Everything not listed under "changes" below stays the same as in the real run.
    python scripts/make_tiny_run.py
"""
import json
import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent.parent
STEPS = 3

os.umask(0o077)  # the new files hold licensed text, so only you can read them
settings = yaml.safe_load(open(REPO / "scripts" / "reranker_il_pcsr.yaml"))
examples_needed = STEPS * settings["training"]["grad_accum"]


def shortest_pair(row):
    """Rank an example by its shortest pair, so that all 4 pairs of the chosen ones are long."""
    return len(row["query"]) + min(len(text) for text in row["positives"] + row["negatives"])


with open(REPO / settings["data"]["train_path"], encoding="utf-8") as f:
    rows = {row["query"]: row for row in map(json.loads, f)}  # one per judgment, as Bhaskera merges repeats
longest = sorted(rows.values(), key=shortest_pair, reverse=True)[:examples_needed]
with open(REPO / "data_il_pcsr" / "train_tiny.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in longest)

# The changes
settings["data"]["train_path"] = "data_il_pcsr/train_tiny.jsonl"
settings["data"]["val_path"] = "data_il_pcsr/train_tiny.jsonl"
settings["training"]["max_steps"] = STEPS
settings["training"]["warmup_steps"] = 1
settings["reranker"]["eval_max_queries"] = 4
settings["evaluation"]["validation"]["every_n_steps"] = STEPS
settings["checkpoint"]["save_dir"] = "ml_states/il_pcsr_tiny"
settings["logging"]["run_name"] = "il_pcsr_tiny"
with open(REPO / "data_il_pcsr" / "tiny.yaml", "w") as f:
    yaml.safe_dump(settings, f, sort_keys=False)

print(f"Wrote data_il_pcsr/train_tiny.jsonl ({len(longest)} examples, each pair at least "
      f"{shortest_pair(longest[-1]):,} characters) and data_il_pcsr/tiny.yaml ({STEPS} steps)")
