"""
Learned decision trust through the REAL System One API: does trust learned from outcomes
make the node's mixed decisions better and better calibrated?

Three phases against one node's /decide (default node1):

  before : held-out questions decided with the node's current decision trust. On a fresh
           node every adapter has 0 trust, so the mix uses EQUAL weights.
  learn  : other questions decided with EVERY node's adapter in the mix (from_nodes = all, so
           a low-trust peer is still scored), then the correct option is sent to
           POST /decide/feedback. Each member is scored by its Brier skill against the gold
           option and its node's decision trust moves up (helped) or down (did not).
  after  : the same held-out questions again, now mixed with the LEARNED decision trust.

Nothing is hand-set: the weights in "after" come only from committed outcomes in "learn".

Outputs (experiments/results/system_one/<tag>/raw/):
  decision_trust_learning.csv    one row per decision: phase, qid, gold, choice, correct, p_gold, brier,
                                 confidence, weights per node
  decision_trust_trajectory.csv  each node's decision trust after every --snapshot-every learn decisions

Start from a fresh decision trust (delete <data_dir>/decision_trust.json on the queried node and
restart it), otherwise "before" already uses trust learned in an earlier run.

    Bhaskera-serve/.venv/bin/python experiments/learn_decision_trust.py --tag ag_news_n4_a0.1_s0_s1 \\
        --test 200 --learn 300
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys

import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROWS = ["phase", "step", "qid", "gold", "choice", "correct", "p_gold", "brier", "confidence", "weights", "note"]
TRAJ = ["step", "node_id", "decision_trust", "decision_feedback"]


def brier(probs, gold):
    return sum((p - (1.0 if i == gold else 0.0)) ** 2 for i, p in enumerate(probs))


def ece(conf, correct, bins=10):
    """Expected calibration error of the top choice, equal-width bins."""
    n, total = len(conf), 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(conf) if (lo < c <= hi) or (b == 0 and c == 0.0)]
        if idx:
            acc = sum(correct[i] for i in idx) / len(idx)
            avg = sum(conf[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(acc - avg)
    return total


def adapters(url):
    return requests.get(url + "/adapters", timeout=30).json().get("adapters", [])


def decide(url, q, options, k, from_nodes=None):
    body = {"state": q.get("state", ""), "question": q["question"], "options": options, "k": k}
    if from_nodes:
        body["from_nodes"] = from_nodes
    r = requests.post(url + "/decide", json=body, timeout=900).json()
    if not r.get("success"):
        raise RuntimeError(r.get("message", "decide failed"))
    return r["result"]


def row_of(phase, step, q, res):
    d, gold = res["decision"], q["label"]
    return {"phase": phase, "step": step, "qid": q.get("id", step), "gold": gold, "choice": d["choice"],
            "correct": int(d["choice"] == gold), "p_gold": round(d["probabilities"][gold], 6),
            "brier": round(brier(d["probabilities"], gold), 6), "confidence": round(d["confidence"], 6),
            "weights": json.dumps({s["node_id"]: round(s["weight"], 4) for s in res.get("sources", [])}),
            "note": (res.get("note") or "")[:120]}


def summary(rows):
    if not rows:
        return "no decisions"
    acc = sum(r["correct"] for r in rows) / len(rows)
    br = sum(r["brier"] for r in rows) / len(rows)
    e = ece([r["confidence"] for r in rows], [r["correct"] for r in rows])
    return f"accuracy {acc:.3f}  Brier {br:.4f}  ECE {e:.4f}  (n={len(rows)})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--url", default="http://127.0.0.1:8545", help="the node whose decisions are measured")
    ap.add_argument("--test", type=int, default=200, help="held-out questions (before and after)")
    ap.add_argument("--learn", type=int, default=300, help="questions whose outcome is fed back")
    ap.add_argument("--k", type=int, default=4, help="adapters mixed in before/after")
    ap.add_argument("--snapshot-every", type=int, default=10)
    a = ap.parse_args()
    url = a.url.rstrip("/")

    data = os.path.join(REPO, "experiments", "data", a.tag)
    options = json.load(open(os.path.join(data, "meta.json")))["labels"]
    qs = [json.loads(l) for l in open(os.path.join(data, "test_global.jsonl"), encoding="utf-8") if l.strip()]
    random.Random(11).shuffle(qs)
    if len(qs) < a.test + a.learn:
        raise SystemExit(f"need {a.test + a.learn} questions, have {len(qs)}")
    test, learn = qs[: a.test], qs[a.test: a.test + a.learn]

    ads = adapters(url)
    nodes = sorted({x["node_id"] for x in ads})
    if sum(int(x.get("decision_feedback", 0) or 0) for x in ads):
        print("WARNING: this node already has decision feedback; 'before' is not equal-weight. "
              "Delete its decision_trust.json and restart it for a clean run.", file=sys.stderr)
    print(f"nodes: {nodes}", flush=True)

    out = os.path.join(REPO, "experiments", "results", "system_one", a.tag, "raw")
    os.makedirs(out, exist_ok=True)
    f_rows = open(os.path.join(out, "decision_trust_learning.csv"), "w", newline="", encoding="utf-8")
    f_traj = open(os.path.join(out, "decision_trust_trajectory.csv"), "w", newline="", encoding="utf-8")
    w_rows, w_traj = csv.DictWriter(f_rows, ROWS), csv.DictWriter(f_traj, TRAJ)
    w_rows.writeheader()
    w_traj.writeheader()

    def snapshot(step):
        for x in adapters(url):
            w_traj.writerow({"step": step, "node_id": x["node_id"], "decision_trust": x.get("decision_trust", 0.0),
                             "decision_feedback": x.get("decision_feedback", 0)})
        f_traj.flush()

    results = {"before": [], "after": []}

    def measure(phase):
        for i, q in enumerate(test):
            try:
                r = row_of(phase, i, q, decide(url, q, options, a.k))
            except Exception as e:
                print(f"{phase} {i} failed: {e}", file=sys.stderr)
                continue
            results[phase].append(r)
            w_rows.writerow(r)
        f_rows.flush()
        print(f"{phase:<7} {summary(results[phase])}", flush=True)

    measure("before")

    snapshot(0)
    skills = {}  # node -> list of Brier skills
    for i, q in enumerate(learn, 1):
        try:
            res = decide(url, q, options, len(nodes), from_nodes=nodes)
            w_rows.writerow(row_of("learn", i, q, res))
            if res.get("request_id"):
                fb = requests.post(url + "/decide/feedback", json={"request_id": res["request_id"], "gold": q["label"]},
                                   timeout=60).json()
                if fb.get("success"):
                    for m in fb["result"]["members"]:
                        skills.setdefault(m["node_id"], []).append(m["skill"])
                else:
                    print(f"feedback rejected: {fb.get('message')}", file=sys.stderr)
        except Exception as e:
            print(f"learn {i} failed: {e}", file=sys.stderr)
        if i % a.snapshot_every == 0 or i == len(learn):
            snapshot(i)
    f_rows.flush()

    print("\nnode            mean skill  decision trust  feedback")
    final = {x["node_id"]: x for x in adapters(url)}
    for n in nodes:
        sk = skills.get(n, [])
        x = final.get(n, {})
        print(f"{n[:14]:<15} {sum(sk) / len(sk) if sk else float('nan'):+.3f}      "
              f"{float(x.get('decision_trust', 0.0)):+.3f}          {x.get('decision_feedback', 0)}")
    print()

    measure("after")
    print("\nbefore (equal weights on a fresh node) vs after (learned decision trust):")
    print(f"  before {summary(results['before'])}")
    print(f"  after  {summary(results['after'])}")
    print("->", os.path.join(out, "decision_trust_learning.csv"))


if __name__ == "__main__":
    main()
