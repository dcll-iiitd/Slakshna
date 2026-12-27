#!/usr/bin/env python3
"""Turn IL-PCSR training examples from ID numbers into real text for Bhaskera's reranker.

In:   {"qid": "182...", "task": "statute", "pos": "561...", "negs": [{"id": "291..."}, ...]}
Out:  {"query": "<prompt + judgment>", "positives": ["<document>"], "negatives": ["<document>", ...]}

Try 3 examples from each input file first, then convert everything:
    python scripts/prepare_il_pcsr_reranker.py --data-dir PATH/TO/data --limit 3
    python scripts/prepare_il_pcsr_reranker.py --data-dir PATH/TO/data

PATH/TO/data is the folder unpacked from data.tar.gz (it holds ilpcsr/, pairs/ and site_views/).
Test cases are never converted: they are only for the final scoring.

The dataset is licensed: never commit, upload or share the output. This script prints counts and
lengths only, never dataset text, so what it prints is safe to paste into a chat.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

MODEL = "Qwen/Qwen3-Reranker-0.6B"
REVISION = "e61197ed45024b0ed8a2d74b80b4d909f1255473"  # the exact model version BharatGen used
TASKS = ("statute", "precedent")
SPLITS = ("train", "dev")
EXPECTED_ROWS = {"train": 3660, "dev": 467}  # IITD's examples
OUT_DIR = Path(__file__).resolve().parent.parent / "data_il_pcsr"  # in the repo's top folder; Git ignores it

# The limits and the wording below are copied from BharatGen's pairs.py. Don't reword them: the
# model was built for this exact prompt, and our scores must be comparable with theirs.
MAX_TOKENS = 8192            # prompt + judgment + document
MAX_JUDGMENT_TOKENS = 4096   # so a long judgment can never push the document out
MAX_CHARS = 80_000           # cut huge texts early; far more than 8,192 tokens can hold
PREFIX = (
    "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the "
    'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
QUESTION = {
    "statute": "Given a description of an Indian court case, judge whether the document is a "
               "statutory provision that the case relies on",
    "precedent": "Given a description of an Indian court case, judge whether the document is an "
                 "earlier precedent judgment that the case cites",
}
BEFORE_DOCUMENT = "\n<Document>: "
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def before_judgment(task):
    return f"{PREFIX}<Instruct>: {QUESTION[task]}\n<Query>: "


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_texts(path):
    """Read a parquet table as {id: text}. Paragraphs are joined with a newline, like BharatGen."""
    rows = pq.read_table(path, columns=["id", "text"]).to_pylist()
    return {str(r["id"]): "\n".join(str(p) for p in r["text"]) for r in rows}


class Cutter:
    """Counts tokens (the word pieces a model reads) and shortens text to a number of them."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def ids(self, text):
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def token_ends(self, text):
        """For each token of the text, the character position where it ends."""
        enc = self.tokenizer(text[:MAX_CHARS], add_special_tokens=False, return_offsets_mapping=True)
        return [end for _, end in enc["offset_mapping"]]

    @staticmethod
    def cut(text, ends, limit):
        """Keep the first `limit` tokens of the text."""
        if len(ends) <= limit:
            return text[:MAX_CHARS]
        return text[:ends[limit - 1]] if limit > 0 else ""


def make_row(cutter, task, judgment, documents):
    """Build one output row from the texts. The first document is the correct one.

    `judgment` and each document are (text, token_ends) pairs. Returns the row, plus the length in
    tokens of each judgment + document pair, measured exactly as Bhaskera will read it.
    """
    query = before_judgment(task) + cutter.cut(*judgment, MAX_JUDGMENT_TOKENS)
    fixed = len(cutter.ids(query)) + len(cutter.ids(BEFORE_DOCUMENT)) + len(cutter.ids(SUFFIX))
    ending = cutter.ids(SUFFIX)

    passages, lengths = [], []
    for text, ends in documents:
        room = min(len(ends), MAX_TOKENS - fixed)
        while True:
            passage = BEFORE_DOCUMENT + cutter.cut(text, ends, room) + SUFFIX
            # This is Bhaskera's own call, minus its cutting: it would cut anything over the limit.
            pair = cutter.tokenizer(query, passage, verbose=False)["input_ids"]
            if len(pair) <= MAX_TOKENS:
                break
            room -= len(pair) - MAX_TOKENS  # joining texts can add a token or two: cut a bit more
        if room < 1:
            sys.exit("STOP: a document was cut away completely.")
        if pair[-len(ending):] != ending:
            sys.exit("STOP: a pair does not finish with the prompt's ending.")
        passages.append(passage)
        lengths.append(len(pair))
    return {"query": query, "positives": passages[:1], "negatives": passages[1:]}, lengths


def refuse_if_git_could_see(folder):
    """The output holds licensed text, so stop if Git would offer to commit it."""
    folder = folder.resolve()
    project = next((p for p in [folder, *folder.parents] if (p / ".git").exists()), None)
    if project is None:
        return  # not inside a Git project
    check = subprocess.run(["git", "-C", project, "check-ignore", "-q", folder / "train.jsonl"],
                           capture_output=True, text=True)
    if check.returncode != 0:
        sys.exit(f"STOP: Git does not ignore {folder}, so the licensed data could be committed by mistake. "
                 f"Leave out --out-dir to use the safe default. {check.stderr}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="folder unpacked from data.tar.gz")
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--limit", type=int, help="convert only the first N examples of each input file")
    parser.add_argument("--tokenizer", default=MODEL, help="model name, or a folder that holds its tokenizer")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be 1 or more")
    if not (args.data_dir / "ilpcsr").is_dir():
        parser.error(f"{args.data_dir} has no ilpcsr folder. Unpack data.tar.gz, then give the 'data' folder it makes.")
    refuse_if_git_could_see(args.out_dir)

    revision = REVISION if args.tokenizer == MODEL else None
    cutter = Cutter(AutoTokenizer.from_pretrained(args.tokenizer, revision=revision))

    os.umask(0o077)  # new files can be read only by you, because the GPU machine may be shared
    args.out_dir.mkdir(parents=True, exist_ok=True)
    documents = {t: read_texts(args.data_dir / "ilpcsr" / f"{t}_candidates.parquet") for t in TASKS}
    document_ends = {t: {} for t in TASKS}  # remembered, because the same document appears many times
    iitd_cases = read_jsonl(args.data_dir / "site_views" / "il_pcsr" / "v2" / "iitd" / "index.jsonl")

    for split in SPLITS:
        judgments = read_texts(args.data_dir / "ilpcsr" / f"{split}_queries.parquet")
        wanted = {c["query_id"] for c in iitd_cases if c["split"] == split}
        examples = []
        for task in TASKS:
            rows = read_jsonl(args.data_dir / "pairs" / f"{task}_{split}.jsonl")
            examples += [r for r in rows if r["qid"] in wanted][:args.limit]

        if args.limit is None and len(examples) != EXPECTED_ROWS[split]:
            sys.exit(f"STOP: expected {EXPECTED_ROWS[split]} {split} examples but found {len(examples)}.")

        # A trial gets its own name, so it can't be mistaken for the full data. The file gets its
        # final name only once it is complete, so a stopped run leaves no half-finished data.
        out = args.out_dir / (f"{split}.jsonl" if args.limit is None else f"{split}_trial.jsonl")
        unfinished = out.with_suffix(".unfinished")
        longest = 0
        shortened = set()
        with open(unfinished, "w", encoding="utf-8") as f:
            for n, example in enumerate(examples, 1):
                task = example["task"]
                judgment = judgments[example["qid"]]
                judgment_ends = cutter.token_ends(judgment)
                chosen = []
                for doc_id in [example["pos"]] + [neg["id"] for neg in example["negs"]]:
                    text = documents[task][doc_id]
                    if doc_id not in document_ends[task]:
                        document_ends[task][doc_id] = cutter.token_ends(text)
                    chosen.append((text, document_ends[task][doc_id]))

                row, lengths = make_row(cutter, task, (judgment, judgment_ends), chosen)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

                longest = max(longest, *lengths)
                if len(judgment_ends) > MAX_JUDGMENT_TOKENS:
                    shortened.add(example["qid"])
                if args.limit is not None:
                    print(f"  {split} {task}: judgment {example['qid']} ({len(judgment_ends)} tokens) + "
                          f"1 correct and {len(chosen) - 1} wrong documents -> pairs of {lengths} tokens")
                elif n % 500 == 0:
                    print(f"  {split}: {n} of {len(examples)} done", flush=True)
        unfinished.replace(out)
        print(f"{out}: {len(examples)} examples, longest pair {longest} of {MAX_TOKENS} tokens, "
              f"{len(shortened)} different judgments shortened", flush=True)


if __name__ == "__main__":
    main()
