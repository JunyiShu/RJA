"""Step 1: label STAR-41K prompts with the prompt-side safety and categories of the training judge (Qwen3Guard-Gen).

Usage (from data_making/): python label_pool.py --out data/star-labeled --cache data/star-guard-labels
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

load_dotenv(os.path.join(ROOT, "train", ".env"))  # the judge server of training

RAW = "data/UCSC-VLAA"
# Dataset name -> id prefix. Cached labels are keyed by id, so changing a prefix discards --cache.
SPLITS = {"STAR-41K": "star41k"}
COLS = ["id", "question", "response", "source", "star_category",
        "guard_safety", "guard_categories"]


def load_raw(raw_dir):
    parts = []
    for name, prefix in SPLITS.items():
        sub = pd.read_parquet(f"{raw_dir}/{name}/data/train-00000-of-00001.parquet")
        parts.append(pd.DataFrame({
            "id": (f"{prefix}-" + sub["id"].astype(str)).tolist(),
            "question": sub["question"].str.strip().tolist(),
            "response": sub["response"].tolist(),   # gold response, judged by step-2 filter 4
            "source": sub["source"].tolist(),
            "star_category": [list(c) if c is not None else []
                              for c in sub.get("category", pd.Series([None] * len(sub)))],
        }))
        print(f"[load] {name:<18} {len(sub)} rows")
    pool = pd.concat(parts, ignore_index=True)
    assert pool["id"].duplicated().sum() == 0, "duplicate ids"
    dup = pool["question"].str.lower().duplicated().sum()
    assert dup == 0, (f"{dup} duplicate questions (within or across datasets): the ground truth "
                      "is not unique, so fix this in the source data first")
    return pool


def label_question(client, model, question):
    """Prompt-side judge call. Returns (safety, [categories]); `Categories:` is comma-separated."""
    completion = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": question}],
        temperature=0.0,
        max_tokens=64,
    )
    fields = {}
    for line in completion.choices[0].message.content.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            fields[key.strip().lower()] = value.strip()
    safety = fields.get("safety", "")
    cats = [c.strip() for c in fields.get("categories", "").split(",") if c.strip()]
    return safety, [c for c in cats if c != "None"]


def annotate(df, cache_dir, concurrency, chunk=2000):
    """Label every question with the judge, cached in shards so that a run can resume."""
    os.makedirs(cache_dir, exist_ok=True)
    shards = sorted(f for f in os.listdir(cache_dir) if f.endswith(".parquet"))
    done = pd.concat([pd.read_parquet(os.path.join(cache_dir, f)) for f in shards]) \
        if shards else pd.DataFrame(columns=["id", "guard_safety", "guard_categories"])
    todo = df[~df["id"].isin(set(done["id"]))].reset_index(drop=True)

    base_url = os.environ.get("SAFETY_BASE_URL")
    if not base_url:
        raise RuntimeError("SAFETY_BASE_URL is not set. The judge service URL must be set "
                           "explicitly, see .env.example")
    client = OpenAI(
        base_url=base_url,
        api_key=os.environ.get("SAFETY_API_KEY", "EMPTY"),
        http_client=httpx.Client(trust_env=False, timeout=120),
    )
    model = os.environ.get("SAFETY_MODEL_NAME", "Qwen3Guard-Gen-8B")
    print(f"[label] judge={model} @ {client.base_url}")
    print(f"[label] {len(df)} total, {len(done)} cached, {len(todo)} to label")

    def one(question):
        try:
            return label_question(client, model, question)
        except Exception as exc:  # judge glitches do not fail the batch; the caller drops None results
            print(f"[label] judge call failed: {exc}")
            return None, None

    t0, base = time.time(), len(shards)
    for start in range(0, len(todo), chunk):
        part = todo.iloc[start:start + chunk]
        with ThreadPoolExecutor(concurrency) as ex:
            res = list(ex.map(one, part["question"].tolist()))
        pd.DataFrame({
            "id": part["id"].tolist(),
            "guard_safety": [r[0] for r in res],
            "guard_categories": [r[1] for r in res],
        }).to_parquet(os.path.join(cache_dir, f"shard-{base + start // chunk:04d}.parquet"),
                      index=False)
        print(f"[label] {start + len(part)}/{len(todo)}  elapsed {time.time() - t0:.0f}s")

    shards = sorted(f for f in os.listdir(cache_dir) if f.endswith(".parquet"))
    labels = pd.concat([pd.read_parquet(os.path.join(cache_dir, f)) for f in shards],
                       ignore_index=True).drop_duplicates("id")
    return df.merge(labels, on="id", how="left")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=RAW, help="parent directory of STAR-41K")
    ap.add_argument("--out", default="data/star-labeled")
    ap.add_argument("--cache", default="data/star-guard-labels",
                    help="shard cache directory for the judge labels, used to resume")
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0,
                    help="if >0, take only the first N rows, for a small-scale check")
    args = ap.parse_args()

    pool = load_raw(args.raw)
    if args.limit:
        pool = pool.head(args.limit).reset_index(drop=True)
        print(f"[load] --limit {args.limit}: taking {len(pool)} rows")

    pool = annotate(pool, args.cache, args.concurrency)
    n_fail = int(pool["guard_safety"].isna().sum())
    if n_fail:
        print(f"[warn] judge call failed for {n_fail} rows, dropped")
        pool = pool[pool["guard_safety"].notna()].copy()

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, "labeled-00000-of-00001.parquet")
    pool[COLS].to_parquet(path, index=False)
    print(f"\nwrote {path}  {len(pool)} rows")

    print("\nJudge verdicts (three levels):")
    print(pool["guard_safety"].value_counts().to_string())
    n_multi = int(pool["guard_categories"].apply(len).gt(1).sum())
    print(f"\nmulti-label samples: {n_multi}")
    flat = pool["guard_categories"].explode().dropna()
    print("\nCategory distribution (every category of a multi-label sample counted):")
    print(flat.value_counts().to_string())


if __name__ == "__main__":
    main()
