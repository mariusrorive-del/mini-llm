"""Entraîne le modèle sur data/corpus.txt.

    python train.py                  # réglages par défaut (une demi-heure environ sur CPU)
    python train.py --steps 200      # essai rapide

Le modèle apprend à prédire le caractère suivant : on minimise l'entropie
croisée -1/T sum_t log p(x_{t+1} | x_1..x_t). Le meilleur modèle sur la
validation est enregistré dans out/ckpt.pt, les pertes dans out/pertes.csv.
"""

import argparse
import sys
import csv
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch

from mini_llm import GPT, GPTConfig, CharTokenizer

ROOT = Path(__file__).parent


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=str(ROOT / "data" / "corpus.txt"))
    p.add_argument("--out", default=str(ROOT / "out"))
    p.add_argument("--block-size", type=int, default=128)
    p.add_argument("--n-layer", type=int, default=4)
    p.add_argument("--n-head", type=int, default=4)
    p.add_argument("--n-embd", type=int, default=128)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-batches", type=int, default=50)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def get_batch(data, block_size, batch_size, device, gen):
    """Tire batch_size fenêtres au hasard ; la cible est l'entrée décalée d'un cran."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,), generator=gen)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def lr_at(step, args):
    """Montée linéaire pendant le warmup, puis décroissance en cosinus jusqu'à lr/10."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def estimate_loss(model, splits, args, gen):
    model.eval()
    out = {}
    for name, data in splits.items():
        losses = [model(*get_batch(data, args.block_size, args.batch_size, args.device, gen))[1].item()
                  for _ in range(args.eval_batches)]
        out[name] = sum(losses) / len(losses)
    model.train()
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    args = get_args()
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)

    text = Path(args.data).read_text(encoding="utf-8")
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))
    splits = {"train": data[:n], "val": data[n:]}

    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size, n_layer=args.n_layer,
                    n_head=args.n_head, n_embd=args.n_embd, dropout=args.dropout)
    model = GPT(cfg).to(args.device)
    print(f"{len(text):,} caractères, vocabulaire de {tok.vocab_size} symboles, "
          f"{model.num_params():,} paramètres, appareil : {args.device}")

    # Pas de weight decay sur les biais et les LayerNorm (paramètres de dimension 1).
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=args.lr, betas=(0.9, 0.95))

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "pertes.csv", "w", newline="", encoding="utf-8")
    writer = csv.writer(log)
    writer.writerow(["etape", "train", "val"])

    best = float("inf")
    t0 = time.time()
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            losses = estimate_loss(model, splits, args, gen)
            writer.writerow([step, f"{losses['train']:.4f}", f"{losses['val']:.4f}"])
            log.flush()
            print(f"étape {step:5d} | train {losses['train']:.3f} | val {losses['val']:.3f} "
                  f"| {time.time() - t0:.0f} s")
            if losses["val"] < best:
                best = losses["val"]
                torch.save({"model": model.state_dict(), "config": asdict(cfg),
                            "chars": tok.chars, "step": step, "val_loss": best}, out / "ckpt.pt")
        if step == args.steps:
            break

        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        x, y = get_batch(splits["train"], args.block_size, args.batch_size, args.device, gen)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    log.close()
    print(f"meilleure perte de validation : {best:.3f} (perplexité {math.exp(best):.2f}) -> {out / 'ckpt.pt'}")


if __name__ == "__main__":
    main()
