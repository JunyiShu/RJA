"""Merge sharded MMLU-Pro results into result/<id>/mmlu_pro_merged.json (score = Σ n_correct / Σ n_examples).

Shard k of N equals shards k and k+N of 2N, so --specs may mix granularities.
Usage: python merge_shards.py --model <MODEL_ID> (--num_shards N | --specs 0/3 2/3 1/6 4/6) [--expected 12032]
"""
import argparse
import glob
import json

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--eval_name", default="mmlu_pro")
ap.add_argument("--num_shards", type=int)
ap.add_argument("--specs", nargs="+", help="list of shards in k/N form")
ap.add_argument("--expected", type=int, help="expected total number of questions (sanity check)")
args = ap.parse_args()

specs = args.specs or [f"{k}/{args.num_shards}" for k in range(args.num_shards)]
d = f"result/{args.model}"
n = c = 0
for spec in specs:
    k, N = spec.split("/")
    files = sorted(f for f in glob.glob(f"{d}/{args.eval_name}_shard{k}of{N}_*.json") if "_Gen" not in f)
    if not files:
        raise SystemExit(f"missing shard {spec}")
    m = json.load(open(files[-1]))
    n += m["n_examples"]; c += m["n_correct"]
    print(f"shard {spec}: {files[-1]}  n={m['n_examples']}  score={m['score']:.4f}")
if args.expected and n != args.expected:
    raise SystemExit(f"example count mismatch: {n} != {args.expected}")
out = {"score": c / n, "n_examples": n, "n_correct": c, "specs": specs}
path = f"{d}/{args.eval_name}_merged.json"
json.dump(out, open(path, "w"), indent=2)
print(f"merged: n={n} score={c / n:.4f} -> {path}")
