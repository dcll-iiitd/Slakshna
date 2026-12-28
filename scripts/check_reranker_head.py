#!/usr/bin/env python3
"""Give Bhaskera a model that already knows how to judge, and check that it scores like the original.

Qwen's reranker judges by comparing two words: score = "yes" minus "no". Bhaskera ignores that and
adds a new scoring head (the last small part, which turns the model's reading into one number) filled
with random numbers. This script saves a copy of the model whose head is "yes" minus "no". Then it
scores the same dev examples with the original (BharatGen's way) and with the copy (loaded and run by
Bhaskera's own code), and compares.

Run it on the GPU machine, inside Bhaskera's Python environment:
    python scripts/check_reranker_head.py

It trains nothing and doesn't change the original model. It never uses the test cases. It prints
numbers only, never dataset text, so what it prints is safe to paste into a chat.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer
from transformers.utils import logging as transformers_logging

from bhaskera.config import Config
from bhaskera.reranker.data import encode_pairs
from bhaskera.reranker.model import build_reranker, export_adapter_state
from bhaskera.reranker.trainer import _autocast, _model_scores

MODEL = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"  # the exact model version BharatGen used
REPO = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda")
MAX_TOKENS = 8192

# Rounding makes small differences normal: between two of BharatGen's own runs of the untrained model,
# it moved scores by 0.06 on average and one score by 1.57. A wrong head should differ by several points.
MAX_AVERAGE_DIFFERENCE = 0.3
MAX_SINGLE_DIFFERENCE = 2.0


def yes_minus_no(original, tokenizer):
    """The head we want: the original's numbers for "yes" minus its numbers for "no"."""
    yes, no = tokenizer.convert_tokens_to_ids(["yes", "no"])
    words = original.lm_head.weight.detach().float()
    return words[yes] - words[no]


def save_copy(original, tokenizer, folder):
    """Save the model in the form Bhaskera loads, with our head in place of a random one."""
    transformers_logging.set_verbosity_error()  # hides "score.weight is newly initialized": we fill it below
    copy = AutoModelForSequenceClassification.from_pretrained(
        MODEL, revision=REVISION, num_labels=1, dtype=torch.bfloat16)
    transformers_logging.set_verbosity_warning()
    with torch.no_grad():
        copy.score.weight.copy_(yes_minus_no(original, tokenizer)[None])
    copy.config.pad_token_id = tokenizer.pad_token_id

    # The folder gets its final name only once it is complete, so a stopped run leaves no broken copy.
    unfinished = folder.with_name(folder.name + ".unfinished")
    copy.save_pretrained(unfinished)
    tokenizer.save_pretrained(unfinished)
    unfinished.rename(folder)


def load_with_bhaskera(folder):
    """Load the copy with Bhaskera's own code and the LoRA settings we will train with."""
    cfg = Config.from_dict({
        "task": "reranker",
        "model": {"name": str(folder), "dtype": "bfloat16"},
        "lora": {"enabled": True, "r": 16, "alpha": 32, "dropout": 0.05, "target_modules": ["q_proj", "v_proj"]},
        "training": {"seed": 13},
    })
    model, tokenizer = build_reranker(cfg, DEVICE)
    return cfg, model.eval(), tokenizer


def check_weights(original, wanted_head, bhaskera_model):
    """Every number inside the loaded copy must equal the original's; the head must be ours."""
    head = export_adapter_state(bhaskera_model)["base_model.model.score.weight"][0]
    if not torch.equal(head, wanted_head.to(torch.bfloat16).float().cpu()):
        sys.exit('STOP: the head Bhaskera loaded is not "yes" minus "no".')
    loaded = {name.removeprefix("base_model.model.").replace(".base_layer.", "."): numbers
              for name, numbers in bhaskera_model.state_dict().items()}
    for name, numbers in original.model.state_dict().items():
        if not torch.equal(numbers, loaded[f"model.{name}"]):
            sys.exit(f"STOP: {name} in the copy differs from the original.")


@torch.no_grad()
def score_original(original, wanted_head, sequences, pad_id):
    """BharatGen's way (score() in their x1_2_rerank.py): pad on the left, read the last position."""
    longest = max(len(s) for s in sequences)
    ids = torch.tensor([[pad_id] * (longest - len(s)) + s for s in sequences], device=DEVICE)
    mask = torch.tensor([[0] * (longest - len(s)) + [1] * len(s) for s in sequences], device=DEVICE)
    last = original.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, -1]
    return (last.float() @ wanted_head).cpu()


@torch.no_grad()
def score_bhaskera(cfg, model, encoded):
    """Bhaskera's way: the same calls as its evaluate()."""
    with _autocast(cfg, DEVICE):
        return _model_scores(model, encoded, DEVICE).float().cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=REPO / "data_il_pcsr" / "dev.jsonl")
    parser.add_argument("--model-dir", type=Path, default=REPO / "ml_models" / "qwen3-reranker-yes-no-head",
                        help="where to save the copy, about 1.2 GB (Git ignores ml_models/)")
    parser.add_argument("--examples", type=int, default=40, help="how many dev examples to score")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"{args.data} not found. Run prepare_il_pcsr_reranker.py first.")
    if args.examples < 1:
        parser.error("--examples must be 1 or more")
    if not torch.cuda.is_available():
        sys.exit("STOP: PyTorch can't see the GPU.")

    print("1. Loading the original model", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    original = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEVICE).eval()
    wanted_head = yes_minus_no(original, tokenizer)

    if args.model_dir.exists():
        print(f"2. Using the copy saved earlier: {args.model_dir}", flush=True)
    else:
        save_copy(original, tokenizer, args.model_dir)
        print(f"2. Saved the copy: {args.model_dir}", flush=True)

    cfg, model, bhaskera_tokenizer = load_with_bhaskera(args.model_dir)
    check_weights(original, wanted_head, model)
    print('3. Weights: identical to the original, and the head is "yes" minus "no"', flush=True)

    with open(args.data, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    count = min(args.examples, len(rows))
    rows = [rows[i * len(rows) // count] for i in range(count)]  # spread evenly, so both tasks are included
    print(f"4. Scoring {count} dev examples both ways (first score = the correct document)", flush=True)

    ours, theirs, alone = [], [], []
    start = time.time()
    for n, row in enumerate(rows, 1):
        passages = row["positives"] + row["negatives"]
        queries = [row["query"]] * len(passages)
        sequences = tokenizer(queries, passages, truncation=True, max_length=MAX_TOKENS)["input_ids"]
        encoded = encode_pairs(bhaskera_tokenizer, queries, passages, MAX_TOKENS)
        if [ids[mask.bool()].tolist() for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"])] != sequences:
            sys.exit("STOP: the copy's tokenizer reads the text differently from the original's.")

        theirs.append(score_original(original, wanted_head, sequences, tokenizer.pad_token_id))
        # The same model and texts, one at a time: shows how much rounding alone moves a score.
        alone.append(torch.cat([score_original(original, wanted_head, [s], tokenizer.pad_token_id)
                                for s in sequences]))
        ours.append(score_bhaskera(cfg, model, encoded))
        if n <= 3 or n % 10 == 0:
            show = lambda scores: " ".join(f"{s:7.2f}" for s in scores.tolist())
            print(f"   example {n:3}: original {show(theirs[-1])} | copy {show(ours[-1])}", flush=True)

    difference = (torch.cat(ours) - torch.cat(theirs)).abs()
    rounding = (torch.cat(alone) - torch.cat(theirs)).abs()
    first = [sum(bool(s[0] > s[1:].max()) for s in scores) for scores in (theirs, ours)]
    print(f"5. Result for {len(difference)} pairs, in {time.time() - start:.0f} seconds, "
          f"at most {torch.cuda.max_memory_allocated() / 2**30:.1f} GB of GPU memory")
    print(f"   original's scores run from {torch.cat(theirs).min():.2f} to {torch.cat(theirs).max():.2f}")
    print(f"   copy against original:       average difference {difference.mean():.3f}, largest {difference.max():.3f}")
    print(f"   original against itself:     average difference {rounding.mean():.3f}, largest {rounding.max():.3f}")
    print(f"   correct document put first:  original {first[0]} of {count}, copy {first[1]} of {count}")

    # Written as "not (... <= ...)" so that a broken score (nan) also counts as a failure.
    if not (difference.mean() <= MAX_AVERAGE_DIFFERENCE and difference.max() <= MAX_SINGLE_DIFFERENCE):
        sys.exit(f"STOP: the scores differ too much (allowed: average {MAX_AVERAGE_DIFFERENCE}, "
                 f"largest {MAX_SINGLE_DIFFERENCE}). Don't train yet.")
    print("PASS: the copy scores like the original.")


if __name__ == "__main__":
    main()
