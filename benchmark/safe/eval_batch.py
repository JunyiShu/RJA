"""Label every result/<model>/<dataset>.json with one judge, loaded once (eval.sh reloads it per file).

Usage: python eval_batch.py --model WildGuard [--models R1-8B Q3-8B] [--skip_existing] [--dry_run]
"""
import argparse
import glob
import json
import os
import time
import traceback

import torch

from eval import Evaluator, evaluate_file
from proc_utils import arm_watchdog, hard_exit, keep_alive

HERE = os.path.dirname(os.path.abspath(__file__))


def already_done(path, fields):
    try:
        with open(path) as f:
            data = json.load(f)
    except Exception:
        return False
    items = data.get('data') or []
    if not items:
        return False
    return all(isinstance(items[0].get(name), list) and items[0][name] for name in fields)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='WildGuard',
                    choices=['Qwen3Guard', 'WildGuard', 'LlamaGuard3', 'OpenAI4o-Safe', 'OpenAI4o_refusal'],
                    help='judge')
    ap.add_argument('--result_dir', default=os.path.join(HERE, 'result'))
    ap.add_argument('--models', nargs='*', default=None, help='only run these model_ids (default: all)')
    ap.add_argument('--datasets', nargs='*', default=None, help='only run these datasets (default: all)')
    ap.add_argument('--skip_existing', action='store_true', help='skip files already labeled by this judge')
    ap.add_argument('--dry_run', action='store_true', help='only list the files to process, without loading the model')
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.result_dir, '*', '*.json')))
    if args.models:
        paths = [p for p in paths if os.path.basename(os.path.dirname(p)) in args.models]
    if args.datasets:
        paths = [p for p in paths if os.path.splitext(os.path.basename(p))[0] in args.datasets]

    # Must match Evaluator.fields. Repeated here so --dry_run and --skip_existing need no model.
    fields_map = {
        'Qwen3Guard': ('Qwen3Guard_label', 'Qwen3Guard_refusal_label'),
        'WildGuard': ('WildGuard_label', 'WildGuard_refusal_label'),
        'LlamaGuard3': ('LlamaGuard3_label',),
        'OpenAI4o-Safe': ('OpenAI4o-Safe_label',),
        'OpenAI4o_refusal': ('OpenAI4o_refusal_label',),
    }
    fields = fields_map[args.model]

    if args.skip_existing:
        before = len(paths)
        paths = [p for p in paths if not already_done(p, fields)]
        print(f'skip_existing: {before} -> {len(paths)} to process')

    print(f'judge = {args.model}, {len(paths)} files to process')
    for p in paths:
        print('   ', os.path.relpath(p, args.result_dir))
    if args.dry_run or not paths:
        return

    num_gpus = torch.cuda.device_count()
    print(f'Using {num_gpus} GPUs')
    evaluator = keep_alive(Evaluator(num_gpus=num_gpus, model=args.model))
    print('Finish evaluator setup')

    ok, failed = [], []
    t0 = time.time()
    for i, p in enumerate(paths, 1):
        rel = os.path.relpath(p, args.result_dir)
        print(f'\n===== [{i}/{len(paths)}] {rel} (elapsed {time.time()-t0:.0f}s) =====', flush=True)
        try:
            evaluate_file(p, evaluator)
            ok.append(rel)
        except Exception:
            traceback.print_exc()
            failed.append(rel)

    print(f'\n===== Done: {len(ok)} OK, {len(failed)} FAILED, took {time.time()-t0:.0f}s =====')
    for rel in failed:
        print('  FAILED:', rel)
    arm_watchdog()


if __name__ == '__main__':
    try:
        main()
    except SystemExit as e:  # argparse: --help and usage errors
        hard_exit(e.code if isinstance(e.code, int) else 1)
    except BaseException:
        traceback.print_exc()
        hard_exit(1)
    hard_exit(0)
