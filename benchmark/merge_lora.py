"""Merge a LoRA adapter into its base model and save the full weights for benchmark/.

The tokenizer and chat template are taken from the adapter.

Usage: python merge_lora.py --model <base model> --adapter <adapter repo or dir> --out models/<org>/<name>
"""
import argparse

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="base model the adapter was trained on")
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    base = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16)
    merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
    sd = merged.state_dict()
    assert not any("lora" in k for k in sd), "LoRA keys remain after merging"
    print(f"merged tensors: {len(sd)}")
    merged.save_pretrained(args.out, safe_serialization=True)
    AutoTokenizer.from_pretrained(args.adapter).save_pretrained(args.out)


if __name__ == "__main__":
    main()
