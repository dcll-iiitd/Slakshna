"""
Exercise the REAL federated-inference system through its HTTP API and record one row per query.

Run this with the nodes in serve mode (experiments/run_nodes.sh <tag> serve). Phases per query node:

  fetch   : for every other node s, drop the cached copy of s's adapter, then send one COLD query
            (adapter must be fetched by hash, verified, attached) and several WARM queries (cache hit).
            -> fetch/attach/TTFT/TPOT for cold vs warm.
  strategy: N held-out questions answered under each selection strategy (self / trust / latest / random),
            greedy decoding, same prompt and system turn the nodes were trained with.
            -> accuracy per strategy through the actual system, plus per-query latency.
  learn   : (with --learn N, runs before "strategy") N graded questions sent round-robin to every
            node's adapter (from_node), each answer's grade posted to POST /infer/feedback
            (score = 1 if correct else 0). This is how inference trust learns which peers answer well;
            every peer gets scored, not only the current favourite. Uses questions disjoint from
            the strategy questions, so the later "trust" strategy is measured on unseen data.
            -> raw/inference_trust.csv: each peer's inference trust after every round-robin cycle.

With --feedback all, the strategy-phase answers are graded into trust as well (online learning).

Output: experiments/results/<tag>/raw/api_queries.csv (+ raw/inference_trust.csv with --learn)
  columns: tag, phase, query_node, method, source_node, qid, label, label_text, pred, correct, invalid, raw,
           adapter_node, adapter_round, cache_hit, select_ms, fetch_ms, attach_ms, model_ttft_ms, ttft_ms,
           tpot_ms, total_ms, n_tokens, n_prompt_tokens, note, ts, request_id, feedback, trust_after

    Bhaskera-serve/.venv/bin/python experiments/eval_api.py --tag ag_news_n4_a0.1_s0 --n 200
    # learn inference trust first, then compare strategies:
    Bhaskera-serve/.venv/bin/python experiments/eval_api.py --tag ag_news_n4_a0.1_s0 --n 200 --learn 100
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
import time

import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "experiments"))
from eval_offline import SYSTEM, parse_label, read_jsonl  # noqa: E402

COLS = ["tag", "phase", "query_node", "method", "source_node", "qid", "label", "label_text", "pred", "correct",
        "invalid", "raw", "adapter_node", "adapter_round", "cache_hit", "select_ms", "fetch_ms", "attach_ms",
        "model_ttft_ms", "ttft_ms", "tpot_ms", "total_ms", "n_tokens", "n_prompt_tokens", "note", "ts",
        "request_id", "feedback", "trust_after"]
TRUST_COLS = ["tag", "query_node", "cycle", "questions_graded", "peer", "inference_trust", "feedback_n",
              "peer_accuracy_so_far"]


def api(k: int) -> str:
    return f"http://127.0.0.1:{8545 + k - 1}"


def wait_ready(tag, n, timeout=900):
    """All nodes up, all sidecars healthy, every node's registry lists all n adapters."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            ok = True
            for k in range(1, n + 1):
                ad = requests.get(api(k) + "/adapters", timeout=5).json().get("adapters", [])
                ok &= len(ad) >= n
                h = requests.get(f"http://127.0.0.1:{8765 + k - 1}/health", timeout=5)
                ok &= h.status_code == 200
            if ok:
                return
        except Exception:
            pass
        time.sleep(5)
    raise SystemExit("nodes did not become ready (registries not complete or a sidecar is down)")


class Recorder:
    def __init__(self, path, cols=COLS):
        self.cols = cols
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(cols)
        self.lock = threading.Lock()

    def add(self, row):
        with self.lock:
            self.w.writerow([row.get(c, "") for c in self.cols])
            self.f.flush()


def send_feedback(k, row):
    """Grade one answer into node k's inference trust: correct -> 1, wrong/invalid -> 0.
    Fills row["feedback"] / row["trust_after"]. No request_id means the base model
    answered (no adapter to credit), so nothing is sent."""
    rid = row.get("request_id")
    if not rid:
        return
    score = 1.0 if row["correct"] else 0.0
    try:
        r = requests.post(api(k) + "/infer/feedback", json={"request_id": rid, "score": score}, timeout=30).json()
    except Exception as e:
        print(f"node{k} feedback failed: {e}", file=sys.stderr)
        return
    if r.get("success"):
        row["feedback"] = score
        row["trust_after"] = r["result"]["trust_after"]
    else:
        print(f"node{k} feedback rejected: {r.get('message')}", file=sys.stderr)


def snapshot_trust(tag, k, cycle, graded, stats, trec):
    """Record node k's current inference trust for every adapter it knows."""
    for x in requests.get(api(k) + "/adapters", timeout=30).json().get("adapters", []):
        peer = ids_by_node_inv.get(x["node_id"], x["node_id"])
        n_ok, n_all = stats.get(peer, (0, 0))
        trec.add({"tag": tag, "query_node": f"node{k}", "cycle": cycle, "questions_graded": graded,
                  "peer": peer, "inference_trust": x.get("inference_trust", ""),
                  "feedback_n": x.get("inference_feedback", ""),
                  "peer_accuracy_so_far": round(n_ok / n_all, 4) if n_all else ""})


def ask(k, q, labels, selection=None, from_node=None, max_tokens=8):
    body = {"prompt": q["prompt"], "max_tokens": max_tokens, "temperature": 0.0, "system": SYSTEM}
    if selection:
        body["selection"] = selection
    if from_node:
        body["from_node"] = from_node
    t0 = time.time()
    r = requests.post(api(k) + "/infer", json=body, timeout=900).json()
    wall = (time.time() - t0) * 1000.0
    if not r.get("success"):
        return None, wall, r
    return r["result"], wall, None


def to_row(tag, phase, k, method, src, q, res, labels, ids):
    raw = res["text"].strip().replace("\n", " ")[:80]
    pred = parse_label(res["text"], labels)
    ad, tm = res.get("adapter") or {}, res.get("timing", {})
    return {
        "tag": tag, "phase": phase, "query_node": f"node{k}", "method": method, "source_node": src,
        "qid": q["id"], "label": q["label"], "label_text": q["label_text"], "pred": pred,
        "correct": int(pred == q["label"]), "invalid": int(pred < 0), "raw": raw,
        "adapter_node": ids.get(ad.get("node_id"), ad.get("node_id", "base")) if ad else "base",
        "adapter_round": ad.get("round", 0), "cache_hit": ad.get("cache_hit", ""),
        "select_ms": tm.get("select_ms"), "fetch_ms": tm.get("fetch_ms"), "attach_ms": tm.get("attach_ms"),
        "model_ttft_ms": tm.get("model_ttft_ms"), "ttft_ms": tm.get("ttft_ms"), "tpot_ms": tm.get("tpot_ms"),
        "total_ms": tm.get("total_ms"), "n_tokens": tm.get("n_tokens"), "n_prompt_tokens": tm.get("n_prompt_tokens"),
        "note": (res.get("note") or "")[:120], "ts": int(time.time()),
        "request_id": res.get("request_id") or "",
    }


def worker(k, a, meta, tests, ids_by_node, rec, trec, errors):
    labels, n = meta["labels"], meta["n_nodes"]
    rng = random.Random(1000 + k)
    try:
        # ---- fetch phase: cold vs warm -----------------------------------------------------------------
        for s in range(1, n + 1):
            if s == k:
                continue
            nid = ids_by_node[s]
            adapters = requests.get(api(k) + "/adapters").json()["adapters"]
            sha = next(x["sha256"] for x in adapters if x["node_id"] == nid)
            cached = os.path.join(REPO, "experiments", "runs", a.tag, f"data-node{k}", "adapters", sha)
            if os.path.isdir(cached):
                shutil.rmtree(cached)  # force a real fetch by hash
            probe = tests[:1 + a.warm]
            for i, q in enumerate(probe):
                res, wall, err = ask(k, q, labels, from_node=nid)
                if res is None:
                    print(f"node{k}<-node{s} query failed: {err}", file=sys.stderr)
                    continue
                rec.add(to_row(a.tag, "fetch", k, "cold" if i == 0 else "warm", f"node{s}", q, res, labels, ids_by_node_inv))
        # ---- learn phase: grade answers from every node's adapter into inference trust ------------------
        if a.learn > 0:
            learn_qs = tests[a.n: a.n + a.learn]  # disjoint from the strategy questions
            stats = {}  # peer -> (correct, answered)
            snapshot_trust(a.tag, k, 0, 0, stats, trec)
            for i, q in enumerate(learn_qs):
                s = 1 + i % n  # round-robin, own adapter included
                res, wall, err = ask(k, q, labels, from_node=ids_by_node[s])
                if res is None:
                    print(f"node{k} learn <- node{s} failed: {err}", file=sys.stderr)
                    continue
                row = to_row(a.tag, "learn", k, "feedback", f"node{s}", q, res, labels, ids_by_node_inv)
                send_feedback(k, row)
                rec.add(row)
                ok, tot = stats.get(row["adapter_node"], (0, 0))
                stats[row["adapter_node"]] = (ok + row["correct"], tot + 1)
                if (i + 1) % n == 0 or i + 1 == len(learn_qs):
                    snapshot_trust(a.tag, k, (i + 1 + n - 1) // n, i + 1, stats, trec)
            print(f"node{k} finished learn ({len(learn_qs)} graded answers)", flush=True)
        # ---- strategy phase ------------------------------------------------------------------------------
        for method in a.methods:
            for q in tests[: a.n]:
                if method == "random":
                    s = rng.choice([x for x in range(1, n + 1)])
                    res, wall, err = ask(k, q, labels, from_node=ids_by_node[s])
                else:
                    res, wall, err = ask(k, q, labels, selection=method)
                if res is None:
                    print(f"node{k} {method} failed: {err}", file=sys.stderr)
                    continue
                row = to_row(a.tag, "strategy", k, method, "", q, res, labels, ids_by_node_inv)
                if a.feedback == "all":
                    send_feedback(k, row)
                rec.add(row)
            print(f"node{k} finished method={method}", flush=True)
    except Exception as e:  # keep other nodes going
        errors.append((k, repr(e)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=200, help="questions per (query node, method)")
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--methods", default="self,trust,latest,random")
    ap.add_argument("--query-nodes", default="all")
    ap.add_argument("--learn", type=int, default=0,
                    help="graded questions per query node sent round-robin to every adapter, with feedback "
                         "into inference trust, before the strategy phase (0 = off)")
    ap.add_argument("--feedback", choices=["learn", "all"], default="learn",
                    help="learn: only learn-phase answers update trust; all: strategy answers too")
    a = ap.parse_args()
    a.methods = a.methods.split(",")

    data_root = os.path.join(REPO, "experiments", "data", a.tag)
    meta = json.load(open(os.path.join(data_root, "meta.json")))
    n = meta["n_nodes"]
    tests = read_jsonl(os.path.join(data_root, "test_global.jsonl"))
    random.Random(7).shuffle(tests)
    if a.learn > 0 and len(tests) < a.n + a.learn:
        raise SystemExit(f"need {a.n + a.learn} test questions for --n {a.n} --learn {a.learn}, have {len(tests)}")

    wait_ready(a.tag, n)
    global ids_by_node_inv
    ids_by_node = {}
    for k in range(1, n + 1):
        for x in requests.get(api(k) + "/adapters").json()["adapters"]:
            if x["is_self"]:
                ids_by_node[k] = x["node_id"]
    ids_by_node_inv = {v: f"node{k}" for k, v in ids_by_node.items()}
    print("node ids:", {f"node{k}": v for k, v in ids_by_node.items()}, flush=True)

    out_dir = os.path.join(REPO, "experiments", "results", a.tag)
    os.makedirs(out_dir, exist_ok=True)
    json.dump({f"node{k}": v for k, v in ids_by_node.items()}, open(os.path.join(out_dir, "node_ids.json"), "w"), indent=2)
    os.makedirs(os.path.join(out_dir, "raw"), exist_ok=True)
    rec = Recorder(os.path.join(out_dir, "raw", "api_queries.csv"))
    trec = Recorder(os.path.join(out_dir, "raw", "inference_trust.csv"), TRUST_COLS) if a.learn > 0 else None
    qn = range(1, n + 1) if a.query_nodes == "all" else [int(x) for x in a.query_nodes.split(",")]
    errors, threads = [], []
    for k in qn:
        t = threading.Thread(target=worker, args=(k, a, meta, tests, ids_by_node, rec, trec, errors))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    if errors:
        print("errors:", errors, file=sys.stderr)
    print("done ->", os.path.join(out_dir, "raw", "api_queries.csv"))
    if trec is not None:
        print("inference trust trajectory ->", os.path.join(out_dir, "raw", "inference_trust.csv"))
        summarise_trust(os.path.join(out_dir, "raw", "inference_trust.csv"))


def summarise_trust(path):
    """Final inference trust vs measured accuracy per (query node, peer): trust should rank
    peers the same way their graded accuracy does."""
    last = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            last[(r["query_node"], r["peer"])] = r  # rows are in time order; keep the latest
    print("\nquery_node  peer     trust    accuracy  feedback_n")
    for (qn, peer), r in sorted(last.items()):
        print(f"{qn:<11} {peer:<8} {float(r['inference_trust'] or 0):+.3f}   {r['peer_accuracy_so_far'] or '-':<8}  {r['feedback_n']}")


if __name__ == "__main__":
    main()
