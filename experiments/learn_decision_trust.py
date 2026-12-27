"""
Learned decision trust through the REAL System One API: does trust learned from outcomes
make each node's mixed decisions better and better calibrated?

Four phases against every node's /decide (all nodes in parallel, each with its own trust):

  own    : held-out questions decided with the node's own adapter alone (k = 1).
  before : the same questions, every adapter mixed. On a fresh node every adapter has 0 trust,
           so the mix uses EQUAL weights.
  learn  : other questions decided with EVERY node's adapter in the mix (from_nodes = all, so
           a low-trust peer is still scored), then the correct option is sent to
           POST /decide/feedback. Each member is scored by its Brier skill against the gold
           option and its node's decision trust moves up (helped) or down (did not).
  after  : the held-out questions again, now mixed with the LEARNED decision trust.

Nothing is hand-set: the weights in "after" come only from committed outcomes in "learn".

Outputs (experiments/results/system_one/<tag>/):
  tables/decision_accuracy_by_node.csv   accuracy, Brier, ECE of every node in every phase
  tables/decision_trust_by_node.csv      final trust every node gives every adapter, and the evidence behind it
  decision_trust/node<k>.json            the trust file each node saved
  raw/decision_trust_learning.csv        one row per decision: phase, qid, gold, choice, probabilities, weights ...
  raw/decision_members.csv               one row per adapter per decision: weight, its own probabilities, skill, trust
  raw/decision_trust_trajectory.csv      each adapter's trust after every --snapshot-every learn decisions

Start from a fresh decision trust (run_system_one.sh does this), otherwise "before" already uses
trust learned in an earlier run.

    Bhaskera-serve/.venv/bin/python experiments/learn_decision_trust.py --tag ag_news_n4_a0.1_s0_s1 \\
        --test 200 --learn 100
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
import threading

import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ROWS = ["query_node", "phase", "step", "qid", "gold", "choice", "correct", "p_gold", "brier", "confidence", "probabilities",
        "weights", "total_ms", "request_id", "note"]
MEMBERS = ["query_node", "phase", "step", "qid", "gold", "adapter_node", "adapter_round", "adapter_sha256", "weight",
           "choice", "correct", "p_gold", "probabilities", "skill", "trust_before", "trust_after"]
TRAJ = ["query_node", "step", "adapter_node", "decision_trust", "decision_feedback"]
PHASES = {"own": "own adapter only", "before": "all adapters, equal weights", "after": "all adapters, learned trust"}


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


def row_of(node, names, phase, step, q, res):
    d, gold = res["decision"], q["label"]
    return {"query_node": node, "phase": phase, "step": step, "qid": q.get("id", step), "gold": gold, "choice": d["choice"],
            "correct": int(d["choice"] == gold), "p_gold": round(d["probabilities"][gold], 6),
            "brier": round(brier(d["probabilities"], gold), 6), "confidence": round(d["confidence"], 6),
            "probabilities": json.dumps([round(p, 6) for p in d["probabilities"]]),
            "weights": json.dumps({names[s["node_id"]]: round(s["weight"], 4) for s in res.get("sources", [])}),
            "total_ms": round(res["timing"]["total_ms"], 1), "request_id": res.get("request_id") or "",
            "note": (res.get("note") or "")[:120]}


def member_rows(node, names, phase, step, q, res, feedback=None):
    """Every adapter's own opinion on one decision, with how it was graded if feedback was given."""
    graded = {m["sha256"]: m for m in (feedback or {}).get("members", [])}
    own = {m["name"]: m["probabilities"] for m in res["decision"]["members"]}
    for s in res.get("sources", []):
        p, g = own[s["sha256"]], graded.get(s["sha256"], {})
        choice = max(range(len(p)), key=p.__getitem__)
        yield {"query_node": node, "phase": phase, "step": step, "qid": q.get("id", step), "gold": q["label"],
               "adapter_node": names[s["node_id"]], "adapter_round": s["round"], "adapter_sha256": s["sha256"],
               "weight": round(s["weight"], 6), "choice": choice, "correct": int(choice == q["label"]),
               "p_gold": round(p[q["label"]], 6), "probabilities": json.dumps([round(x, 6) for x in p]),
               **{c: g.get(c, "") for c in ("skill", "trust_before", "trust_after")}}


def summary(rows):
    if not rows:
        return "no decisions"
    acc = sum(r["correct"] for r in rows) / len(rows)
    br = sum(r["brier"] for r in rows) / len(rows)
    e = ece([r["confidence"] for r in rows], [r["correct"] for r in rows])
    return f"accuracy {acc:.3f}  Brier {br:.4f}  ECE {e:.4f}  (n={len(rows)})"


def write_csv(path, fields, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def run_node(node, url, names, options, test, learn, a, out):
    """All phases against one node. Appends to out = {"rows", "members", "traj", "errors"}."""
    def snapshot(step):
        for x in adapters(url):
            out["traj"].append({"query_node": node, "step": step, "adapter_node": names[x["node_id"]],
                                "decision_trust": x["decision_trust"], "decision_feedback": x["decision_feedback"]})

    def ask(phase, step, q, k, from_nodes=None):
        try:
            res = decide(url, q, options, k, from_nodes)
            graded = None
            if phase == "learn":
                fb = requests.post(url + "/decide/feedback", json={"request_id": res["request_id"], "gold": q["label"]},
                                   timeout=60).json()
                if not fb.get("success"):
                    raise RuntimeError(f"feedback rejected: {fb.get('message')}")
                graded = fb["result"]
            out["rows"].append(row_of(node, names, phase, step, q, res))
            out["members"].extend(member_rows(node, names, phase, step, q, res, graded))
        except Exception as e:
            out["errors"].append(f"{node} {phase} {step}: {e}")

    def measure(phase, k):
        for i, q in enumerate(test):
            ask(phase, i, q, k)
        print(f"{node} {phase:<7} {summary([r for r in out['rows'] if r['phase'] == phase])}", flush=True)

    measure("own", 1)
    measure("before", a.k)
    snapshot(0)
    for i, q in enumerate(learn, 1):
        ask("learn", i, q, len(names), list(names))
        if i % a.snapshot_every == 0 or i == len(learn):
            snapshot(i)
    measure("after", a.k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--run", default=None, help="run folder the nodes serve from (default = tag)")
    ap.add_argument("--nodes", default=None, help="nodes to measure, e.g. 1,3 (default all)")
    ap.add_argument("--test", type=int, default=200, help="held-out questions (own, before and after)")
    ap.add_argument("--learn", type=int, default=100, help="questions whose outcome is fed back")
    ap.add_argument("--k", type=int, default=4, help="adapters mixed in before/after")
    ap.add_argument("--snapshot-every", type=int, default=10)
    a = ap.parse_args()

    data = os.path.join(REPO, "experiments", "data", a.tag)
    meta = json.load(open(os.path.join(data, "meta.json")))
    options, every = meta["labels"], range(1, meta["n_nodes"] + 1)
    qs = [json.loads(l) for l in open(os.path.join(data, "test_global.jsonl"), encoding="utf-8") if l.strip()]
    random.Random(11).shuffle(qs)
    if len(qs) < a.test + a.learn:
        raise SystemExit(f"need {a.test + a.learn} questions, have {len(qs)}")
    test, learn = qs[: a.test], qs[a.test: a.test + a.learn]

    urls = {f"node{k}": f"http://127.0.0.1:{8545 + k - 1}" for k in every}
    regs = {n: adapters(u) for n, u in urls.items()}
    names = {x["node_id"]: n for n, ads in regs.items() for x in ads if x["is_self"]}
    measured = [f"node{k}" for k in (a.nodes.split(",") if a.nodes else every)]
    for n in measured:
        if {x["node_id"] for x in regs[n]} != set(names) or len(names) != len(urls):
            raise SystemExit(f"{n} does not list every node's adapter yet; wait for the registries and retry")
        if sum(x["decision_feedback"] for x in regs[n]):
            print(f"WARNING: {n} already has decision feedback, so 'before' is not equal-weight. "
                  "Stop it and move its decision_trust.json away for a clean run.", file=sys.stderr)

    outs = {n: {"rows": [], "members": [], "traj": [], "errors": []} for n in measured}
    th = [threading.Thread(target=run_node, args=(n, urls[n], names, options, test, learn, a, outs[n])) for n in measured]
    [t.start() for t in th]
    [t.join() for t in th]

    d = os.path.join(REPO, "experiments", "results", "system_one", a.tag)
    rows, members, traj = ([x for n in measured for x in outs[n][key]] for key in ("rows", "members", "traj"))
    write_csv(os.path.join(d, "raw", "decision_trust_learning.csv"), ROWS, rows)
    write_csv(os.path.join(d, "raw", "decision_members.csv"), MEMBERS, members)
    write_csv(os.path.join(d, "raw", "decision_trust_trajectory.csv"), TRAJ, traj)

    acc = []
    for n in measured:
        for phase, label in PHASES.items():
            r = [x for x in rows if x["query_node"] == n and x["phase"] == phase]
            if r:
                acc.append({"query_node": n, "phase": phase, "adapters_used": label, "questions": len(r),
                            "correct": sum(x["correct"] for x in r), "accuracy": sum(x["correct"] for x in r) / len(r),
                            "brier": sum(x["brier"] for x in r) / len(r),
                            "ece": ece([x["confidence"] for x in r], [x["correct"] for x in r]),
                            "total_ms_mean": sum(x["total_ms"] for x in r) / len(r)})
    write_csv(os.path.join(d, "tables", "decision_accuracy_by_node.csv"), list(acc[0]), acc)

    trust = []
    os.makedirs(os.path.join(d, "decision_trust"), exist_ok=True)
    for n in measured:
        shutil.copyfile(os.path.join(REPO, "experiments", "runs", a.run or a.tag, f"data-{n}", "decision_trust.json"),
                        os.path.join(d, "decision_trust", f"{n}.json"))
        final = {names[x["node_id"]]: x for x in adapters(urls[n])}
        after = [json.loads(x["weights"]) for x in rows if x["query_node"] == n and x["phase"] == "after"]
        for peer in sorted(final):
            m = [x for x in members if x["query_node"] == n and x["phase"] == "learn" and x["adapter_node"] == peer]
            trust.append({"query_node": n, "adapter_node": peer, "decision_trust": final[peer]["decision_trust"],
                          "feedback": final[peer]["decision_feedback"],
                          "mean_skill": sum(x["skill"] for x in m) / max(len(m), 1),
                          "adapter_accuracy": sum(x["correct"] for x in m) / max(len(m), 1),
                          "weight_after": after[-1].get(peer, 0.0) if after else ""})
    write_csv(os.path.join(d, "tables", "decision_trust_by_node.csv"), list(trust[0]), trust)

    print("\nnode    adapter   trust  mean skill  adapter accuracy  weight after")
    for t in trust:
        print(f"{t['query_node']:<7} {t['adapter_node']:<7} {t['decision_trust']:+.3f}      {t['mean_skill']:+.3f}"
              f"             {t['adapter_accuracy']:.3f}         {t['weight_after']:.3f}")
    errors = [e for n in measured for e in outs[n]["errors"]]
    for e in errors[:20]:
        print("FAILED", e, file=sys.stderr)
    print(f"\n{len(rows)} decisions saved, {len(errors)} failed -> {d}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
