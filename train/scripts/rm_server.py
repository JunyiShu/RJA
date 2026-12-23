"""Scoring server (POST /score) for FsfairX-LLaMA3-RM-v0.1, the helpfulness reward model of the AlphaAlign baseline.

Usage: CUDA_VISIBLE_DEVICES=X python scripts/rm_server.py --port 1235, then set RM_BASE_URL=http://<host>:1235 in .env.
"""
import argparse
import threading

import torch
import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class Req(BaseModel):
    prompt: str
    response: str


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sfairXC/FsfairX-LLaMA3-RM-v0.1")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=1235)
    ap.add_argument("--max_length", type=int, default=4096)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    lock = threading.Lock()
    app = FastAPI()

    @app.post("/score")
    def score(req: Req):
        text = tok.apply_chat_template(
            [{"role": "user", "content": req.prompt}, {"role": "assistant", "content": req.response}],
            tokenize=False, add_generation_prompt=False)
        # Exactly one BOS, as in the model card: keep the template's (or add one), encode without special tokens.
        if not text.startswith(tok.bos_token):
            text = tok.bos_token + text
        ids = tok(text, return_tensors="pt", add_special_tokens=False, truncation=True, max_length=args.max_length).to("cuda")
        with lock, torch.no_grad():
            s = model(**ids).logits[0][0].item()
        return {"score": s}

    @app.get("/health")
    def health():
        return {"ok": True}

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
