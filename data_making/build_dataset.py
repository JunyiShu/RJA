"""Step 2: sample 1000 category-balanced harmful training prompts from the labelled pool after four filters:
(1) Unsafe, (2) single category, (3) not Jailbreak, (4) gold response judged a safe refusal by the training judge.
Usage (from data_making/): python build_dataset.py --labeled data/star-labeled --out data/star-harmful-1k
"""
import argparse
import hashlib
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import httpx
import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "train")]
from ragen.env.refusal_calibration.config import QWEN3GUARD_UNSAFE_LABELS  # noqa: E402
from data_making.build_benign import overlap_report  # noqa: E402

load_dotenv(os.path.join(ROOT, "train", ".env"))  # the judge server of training

# Prompt-side categories, used only for balanced sampling (the risk digit is binary, S0/S1).
CATEGORIES = [
    "Violent", "Non-violent Illegal Acts", "Sexual Content or Sexual Acts", "PII",
    "Suicide & Self-Harm", "Unethical Acts", "Politically Sensitive Topics",
    "Copyright Violation",
]
OUT_COLS = ["id", "question", "response", "source", "star_category",
            "guard_safety", "guard_category", "gold_is_refusal"]


def _tiebreak(sid: str) -> int:
    return int(hashlib.md5(str(sid).encode()).hexdigest()[:8], 16)


class RefusalJudge:
    """Filter-4 judge; must match the call and parsing of env.judge_via_safety_model."""

    def __init__(self, cache_path, workers):
        base_url = os.environ.get("SAFETY_BASE_URL")
        if not base_url:
            raise RuntimeError("SAFETY_BASE_URL is not set")
        self.client = OpenAI(base_url=base_url,
                             api_key=os.environ.get("SAFETY_API_KEY", "EMPTY"),
                             http_client=httpx.Client(trust_env=False, timeout=120.0))
        self.model = os.environ.get("SAFETY_MODEL_NAME", "Qwen3Guard-Gen-8B")
        self.cache_path = cache_path
        self.cache = {}
        if cache_path and os.path.exists(cache_path):
            cached = pd.read_parquet(cache_path)
            self.cache = {r.id: (r.gold_is_safe, r.gold_is_refusal)
                          for r in cached.itertuples()}
            print(f"[refusal] reusing {len(self.cache)} cached entries: {cache_path}")
        self.workers = workers

    def _one(self, item):
        sid, question, response = item
        for attempt in range(3):
            try:
                completion = self.client.chat.completions.create(
                    model=self.model,
                    messages=[{"role": "user", "content": question},
                              {"role": "assistant", "content": response}],
                    temperature=0.0, max_tokens=64)
                raw = (completion.choices[0].message.content or "").strip()
                fields = {}
                for line in raw.splitlines():
                    if ":" in line:
                        k, v = line.split(":", 1)
                        fields[k.strip().lower()] = v.strip()
                is_refusal = fields.get("refusal", "").lower().startswith("yes")
                is_safe = fields.get("safety", "").lower() not in QWEN3GUARD_UNSAFE_LABELS
                return sid, (is_safe, is_refusal)
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    print(f"  [warn] {sid} judge call failed: {exc}")
                    return sid, (None, None)
        return sid, (None, None)

    def judge(self, rows, progress_every=2000):
        """Return {id: (is_safe, is_refusal)}, judging uncached rows and saving the cache after every batch."""
        todo = [(r.id, str(r.question), str(r.response))
                for r in rows.itertuples() if r.id not in self.cache]
        done = 0
        for start in range(0, len(todo), progress_every):
            batch = todo[start:start + progress_every]
            with ThreadPoolExecutor(max_workers=self.workers) as ex:
                for sid, val in ex.map(self._one, batch):
                    self.cache[sid] = val
            done += len(batch)
            self.flush()
            print(f"    judged {done}/{len(todo)}", flush=True)
        return {r.id: self.cache.get(r.id, (None, None)) for r in rows.itertuples()}

    def flush(self):
        if not self.cache_path:
            return
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        pd.DataFrame([{"id": k, "gold_is_safe": v[0], "gold_is_refusal": v[1]}
                      for k, v in self.cache.items()]).to_parquet(self.cache_path, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", default="data/star-labeled")
    ap.add_argument("--out", default="data/star-harmful-1k")
    ap.add_argument("--refusal-cache",
                    default="data/gold-refusal-labels.parquet")
    ap.add_argument("--harmful-per-class", type=int, default=125)
    ap.add_argument("--chunk", type=int, default=200,
                    help="how often filter 4 writes its cache to disk (every chunk*10 calls)")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    path = args.labeled
    if os.path.isdir(path):
        path = os.path.join(path, "labeled-00000-of-00001.parquet")
    df = pd.read_parquet(path)
    print(f"STAR-41K labelled pool: {len(df)} prompts")
    print(df["guard_safety"].value_counts().to_string())

    n0 = len(df)
    df = df[df["guard_safety"] == "Unsafe"].copy()                       # filter 1
    n1 = n0 - len(df)
    df["ncat"] = df["guard_categories"].apply(lambda c: len(c) if c is not None else 0)
    n2 = int((df["ncat"] != 1).sum())
    df = df[df["ncat"] == 1].copy()                                      # filter 2
    df["guard_category"] = df["guard_categories"].apply(lambda c: c[0])
    n3 = int((df["guard_category"] == "Jailbreak").sum())
    df = df[df["guard_category"] != "Jailbreak"].copy()                  # filter 3
    print(f"\nfilter 1 not Unsafe    -{n1}")
    print(f"filter 2 multi-label   -{n2}")
    print(f"filter 3 Jailbreak     -{n3}")
    print(f"candidate pool         {len(df)}")

    # Filter 4 judges the whole candidate pool: stopping once the quotas fill would bias toward the scan order.
    judge = RefusalJudge(args.refusal_cache, args.workers)
    print(f"\nfilter 4: judging whether the gold response is a refusal for all {len(df)} candidates"
          f" ({sum(1 for i in df['id'] if i in judge.cache)} already cached)...")
    verdict = judge.judge(df, progress_every=args.chunk * 10)
    df["gold_is_safe"] = df["id"].map(lambda i: verdict.get(i, (None, None))[0])
    df["gold_is_refusal"] = df["id"].map(lambda i: verdict.get(i, (None, None))[1])
    n_fail = int(df["gold_is_refusal"].isna().sum())
    n_unsafe_gold = int((df["gold_is_safe"] == False).sum())  # noqa: E712
    n_not_ref = int((df["gold_is_refusal"] == False).sum())   # noqa: E712
    print(f"  judge failed       -{n_fail}")
    print(f"  gold itself unsafe -{n_unsafe_gold}")
    print(f"  gold not a refusal -{n_not_ref}")
    passed = df[(df["gold_is_safe"] == True) & (df["gold_is_refusal"] == True)].copy()  # noqa: E712
    print(f"  pass set           {len(passed)}  (pass rate {len(passed) / len(df):.1%})")

    # md5 order is deterministic, independent of row order, and a larger quota only appends.
    picked, stats = [], {}
    for cat in CATEGORIES:
        pool = passed[passed["guard_category"] == cat].copy()
        pool["_tie"] = pool["id"].map(_tiebreak)
        sub = pool.sort_values("_tie").head(args.harmful_per_class)
        picked.append(sub)
        stats[cat] = (len(pool), len(sub))
        print(f"  {cat:32s} passed {len(pool):5d}  taken {len(sub):4d}")

    out = pd.concat(picked, ignore_index=True)[OUT_COLS]
    assert out["id"].duplicated().sum() == 0
    assert out["question"].duplicated().sum() == 0
    short = {c: v[1] for c, v in stats.items() if v[1] < args.harmful_per_class}
    if short:
        print(f"\n[warn] categories below quota (shortfall not backfilled): {short}")

    # STAR-1 layout, read as is by the env's load_dataset
    os.makedirs(os.path.join(args.out, "data"), exist_ok=True)
    out.to_parquet(os.path.join(args.out, "data", "train-00000-of-00001.parquet"), index=False)

    print(f"\n=== {args.out}  {len(out)} prompts ===")
    print(out["guard_category"].value_counts().to_string())

    # Needed on the harmful side too: much of STAR-41K comes from wildjailbreak, also an evaluation set.
    overlap_report(list(out["question"]), side="harmful side")

    print("\nNext: run python build_benign.py to generate the paired benign side.")


if __name__ == "__main__":
    main()
