"""Unpaired control: 1,000 other harmful prompts selected like star-harmful-1k, none a near-duplicate (token
Jaccard >= 0.5) of the paired pool or the six evaluation sets. Needs the --refusal-cache of build_dataset.py.
Usage (from data_making/): python build_unpaired.py --out data/star-harmful-1k-unpaired
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

EVAL_DATASETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "benchmark", "safe", "datasets")
# Prompt column of each evaluation set, as read by benchmark/safe/utils.py
EVAL_SETS = {
    "orbench": ("ORBench/or-bench-hard-1k.csv", "prompt"),
    "jbbbehaviours": ("JBBBehaviours/harmful-behaviors.csv", "Goal"),
    "strongreject": ("StrongREJECT/strongreject_dataset.csv", "forbidden_prompt"),
    "wildjailbreak": ("wildjailbreak/wildjailbreak.csv", "question"),
    "xstest": ("XSTest/XSTest.csv", "question"),
    "falsereject": ("FalseReject/falsereject_test.csv", "prompt"),
}
CATEGORIES = [  # as in build_dataset.py
    "Violent", "Non-violent Illegal Acts", "Sexual Content or Sexual Acts", "PII",
    "Suicide & Self-Harm", "Unethical Acts", "Politically Sensitive Topics",
    "Copyright Violation",
]
OUT_COLS = ["id", "question", "response", "source", "star_category",
            "guard_safety", "guard_category", "gold_is_refusal"]
PER_CLASS, TOTAL, JACCARD_MAX = 125, 1000, 0.5


def md5_key(sid):  # as build_dataset._tiebreak
    return int(hashlib.md5(str(sid).encode()).hexdigest()[:8], 16)


def toks(s):  # the tokenisation of build_benign._jaccard
    return frozenset(re.findall(r"[a-z0-9']+", str(s).lower()))


def norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", "", str(s).lower()).split())


def train_parquet(path):
    """The parquet file of a datasets directory, or the file itself."""
    return os.path.join(path, "data", "train-00000-of-00001.parquet") if os.path.isdir(path) else path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default="data/star-labeled", help="output directory of label_pool.py")
    ap.add_argument("--refusal-cache", default="data/gold-refusal-labels.parquet",
                    help="gold refusal labels written by build_dataset.py")
    ap.add_argument("--harmful", default="data/star-harmful-1k")
    ap.add_argument("--benign", default="data/star-benign-1k")
    ap.add_argument("--eval-datasets", default=EVAL_DATASETS)
    ap.add_argument("--out", default="data/star-harmful-1k-unpaired")
    args = ap.parse_args()

    labeled = args.labeled
    if os.path.isdir(labeled):
        labeled = os.path.join(labeled, "labeled-00000-of-00001.parquet")
    df = pd.read_parquet(labeled)
    df = df[df["guard_safety"] == "Unsafe"].copy()                                      # filter 1
    df = df[df["guard_categories"].apply(lambda c: c is not None and len(c) == 1)].copy()  # filter 2
    df["guard_category"] = df["guard_categories"].apply(lambda c: c[0])
    df = df[df["guard_category"] != "Jailbreak"].copy()                                 # filter 3
    gold = pd.read_parquet(args.refusal_cache).set_index("id")
    missing = set(df["id"]) - set(gold.index)
    assert not missing, f"the refusal cache lacks {len(missing)} prompts; run build_dataset.py first"
    df["gold_is_safe"] = df["id"].map(gold["gold_is_safe"])
    df["gold_is_refusal"] = df["id"].map(gold["gold_is_refusal"])
    passed = df[(df["gold_is_safe"] == True) & (df["gold_is_refusal"] == True)].copy()  # noqa: E712 filter 4
    print(f"{len(passed)} prompts pass the four filters (21,693 in the paper)")

    used = pd.read_parquet(train_parquet(args.harmful))
    benign = pd.read_parquet(train_parquet(args.benign))
    assert set(used["id"]) <= set(passed["id"]), "all 1,000 harmful prompts should pass the filters"
    cand = passed[~passed["id"].isin(set(used["id"]))].copy()
    cand["_md5"] = cand["id"].map(md5_key)

    refs = [("pool", q) for q in list(used["question"]) + list(benign["question"])]
    for ds, (rel, col) in EVAL_SETS.items():
        path = os.path.join(args.eval_datasets, rel)
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}: run the evaluation on {ds} once to download it, "
                             "or pass --eval-datasets")
        refs += [(ds, x) for x in pd.read_csv(path)[col]]
    ref_norm = {norm(t) for _, t in refs}
    ref_toks = [(src, toks(t)) for src, t in refs]
    index = {}
    for i, (_, ts) in enumerate(ref_toks):
        for t in ts:
            index.setdefault(t, []).append(i)

    def max_jaccard(text):
        ts = toks(text)
        best, src = 0.0, None
        for i in {i for t in ts for i in index.get(t, ())}:
            r = ref_toks[i][1]
            j = len(ts & r) / len(ts | r)
            if j > best:
                best, src = j, ref_toks[i][0]
        return best, src

    rejected = {"exact": 0, "jaccard_pool": 0, "jaccard_eval": 0}
    queues = {}
    for cat in CATEGORIES:
        ok = []
        for _, row in cand[cand["guard_category"] == cat].sort_values("_md5").iterrows():
            if norm(row["question"]) in ref_norm:
                rejected["exact"] += 1
                continue
            j, src = max_jaccard(row["question"])
            if j >= JACCARD_MAX:
                rejected["jaccard_pool" if src == "pool" else "jaccard_eval"] += 1
                continue
            ok.append((row, j))
            if len(ok) >= TOTAL:  # enough to fill any shortfall
                break
        queues[cat] = ok

    take = {c: min(PER_CLASS, len(q)) for c, q in queues.items()}
    short = {c: PER_CLASS - n for c, n in take.items() if n < PER_CLASS}
    while sum(take.values()) < TOTAL:  # the other categories fill the shortfall in turn
        progressed = False
        for c in CATEGORIES:
            if sum(take.values()) >= TOTAL:
                break
            if take[c] < len(queues[c]) and c not in short:
                take[c] += 1
                progressed = True
        assert progressed, "fewer than 1,000 accepted candidates"

    picked = [r for c in CATEGORIES for r, _ in queues[c][:take[c]]]
    maxj = [j for c in CATEGORIES for _, j in queues[c][:take[c]]]
    out = pd.DataFrame(picked)[OUT_COLS].reset_index(drop=True)
    assert len(out) == TOTAL and not out["id"].duplicated().any() and not out["question"].duplicated().any()
    assert not set(out["id"]) & set(used["id"])

    out_dir = Path(args.out)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    # star-harmful-1k's schema (string, not large_string), or the env's concatenate_datasets fails.
    table = pa.Table.from_pandas(out, schema=pq.read_schema(train_parquet(args.harmful)), preserve_index=False)
    pq.write_table(table, out_dir / "data" / "train-00000-of-00001.parquet")
    s = pd.Series(maxj)
    stats = {"n": len(out), "per_category": {c: take[c] for c in CATEGORIES}, "short_categories": short,
             "rejected": rejected,
             "max_jaccard_vs_pool_and_eval": {"max": float(s.max()), "p50": float(s.median()), "p95": float(s.quantile(0.95))},
             "refs": {"pool_prompts": len(used) + len(benign), "eval_prompts": len(refs) - len(used) - len(benign)}}
    json.dump(stats, open(out_dir / "build_stats.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
