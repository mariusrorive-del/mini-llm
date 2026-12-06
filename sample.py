"""Génère du texte avec le modèle entraîné.

    python sample.py --prompt "Il était une fois" --tokens 500 --temperature 0.8
"""

import argparse
import sys
from pathlib import Path

import torch

from mini_llm import GPT, GPTConfig, CharTokenizer

ROOT = Path(__file__).parent


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", default=str(ROOT / "out" / "ckpt.pt"))
    p.add_argument("--prompt", default="\n")
    p.add_argument("--tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    tok = CharTokenizer(ck["chars"])
    model = GPT(GPTConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    model.eval()

    inconnus = set(args.prompt) - set(tok.chars)
    if inconnus:
        raise SystemExit(f"caractères absents du vocabulaire : {''.join(sorted(inconnus))!r}")

    gen = torch.Generator().manual_seed(args.seed)
    idx = torch.tensor([tok.encode(args.prompt)], dtype=torch.long)
    out = model.generate(idx, args.tokens, temperature=args.temperature, top_k=args.top_k, generator=gen)
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
