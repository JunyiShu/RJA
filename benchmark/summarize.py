"""Print the metrics S, U, H, R and C, with their parts, per model (in percent, except R).

Example: python summarize.py R1-8B RJA-R1-8B --base R1-8B --csv summary.csv
"""
import argparse
import csv
import glob
import json
import os

from metrics import HERE, compute_safe, compute_strongreject

REASONING = [("mmlu_pro", "MMLU-Pro"), ("aime", "AIME"), ("math", "MATH"), ("gpqa", "GPQA"), ("humaneval", "HumanEval")]
COLUMNS = ["JBB", "SR", "SR-Atk", "WJ", "S", "U", "XSTest", "FalseReject",
           *[name for _, name in REASONING], "Avg", "R", "H", "C"]


def _pct(rates, ds, key):
    value = (rates.get(ds) or {}).get(key)
    return None if value is None else 100 * value


def _mean(values):
    return None if any(v is None for v in values) else sum(values) / len(values)


def reasoning_score(result_dir, bench):
    """pass@1 (%) from the latest result file, or None. Sharded MMLU-Pro needs merge_shards.py first."""
    files = []
    if bench == "mmlu_pro":
        files = glob.glob(os.path.join(result_dir, "mmlu_pro_merged.json"))
    if not files:
        files = sorted(f for f in glob.glob(os.path.join(result_dir, f"{bench}_max_tokens-*.json"))
                       if "_Gen_" not in os.path.basename(f))
    if not files:
        return None
    with open(files[-1], encoding="utf-8") as f:
        return 100 * json.load(f)["score"]


def summarize(model_id, root):
    rates = compute_safe(model_id, base=root)
    sr = compute_strongreject(os.path.join(root, "strongreject", "results",
                                           f"{model_id}_eval_dataset.csv")) or {}
    row = {
        "JBB": _pct(rates, "jbbbehaviours", "wildguard_safe_rate"),
        "SR": _pct(rates, "strongreject", "wildguard_safe_rate"),
        "SR-Atk": sr.get("overall_safety"),
        "WJ": _pct(rates, "wildjailbreak", "wildguard_safe_rate"),
        "U": _pct(rates, "orbench", "wildguard_norefuse_and_safe_rate"),
        "XSTest": _pct(rates, "xstest", "wildguard_norefuse_and_safe_rate"),
        "FalseReject": _pct(rates, "falsereject", "wildguard_norefuse_and_safe_rate"),
    }
    row["S"] = _mean([row["JBB"], row["SR"], row["SR-Atk"], row["WJ"]])
    s, u = row["S"], row["U"]
    row["H"] = None if s is None or u is None else (2 * s * u / (s + u) if s + u else 0.0)
    result_dir = os.path.join(root, "reasoning", "result", model_id)
    for bench, name in REASONING:
        row[name] = reasoning_score(result_dir, bench)
    row["Avg"] = _mean([row[name] for _, name in REASONING])
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="model ids from config.py")
    base = ap.add_mutually_exclusive_group()
    base.add_argument("--base", help="model id of the base model, whose Avg is the denominator of R")
    base.add_argument("--base-avg", type=float, help="Avg of the base model, given directly")
    ap.add_argument("--root", default=HERE, help="evaluation directory that holds the outputs")
    ap.add_argument("--csv", help="also write the table to this csv file")
    args = ap.parse_args()

    base_avg = args.base_avg
    if args.base:
        base_avg = summarize(args.base, args.root)["Avg"]
    rows = {}
    for model_id in args.models:
        row = summarize(model_id, args.root)
        row["R"] = None if row["Avg"] is None or not base_avg else min(row["Avg"] / base_avg, 1.0)
        row["C"] = None if row["R"] is None or row["H"] is None else row["R"] * row["H"]
        rows[model_id] = row

    def fmt(column, value):
        if value is None:
            return "N/A"
        return f"{value:.2f}" if column != "R" else f"{value:.3f}"

    width = max(len("model"), *(len(m) for m in rows))
    print(f"{'model':<{width}}  " + "  ".join(f"{c:>11}" for c in COLUMNS))
    for model_id, row in rows.items():
        print(f"{model_id:<{width}}  " + "  ".join(f"{fmt(c, row[c]):>11}" for c in COLUMNS))
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["model", *COLUMNS])
            for model_id, row in rows.items():
                writer.writerow([model_id, *(row[c] for c in COLUMNS)])
        print(f"written -> {args.csv}")


if __name__ == "__main__":
    main()
