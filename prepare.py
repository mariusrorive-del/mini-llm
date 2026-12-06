"""Prépare le corpus d'entraînement.

    python prepare.py chemin/vers/texte.txt
    python prepare.py https://www.gutenberg.org/cache/epub/<numéro>/pg<numéro>.txt

Le texte (fichier local ou URL) est nettoyé puis écrit dans data/corpus.txt.
Pour un livre du projet Gutenberg, l'en-tête et la licence sont retirés.
"""

import argparse
import sys
import re
import urllib.request
from pathlib import Path

DATA = Path(__file__).parent / "data"


def lire(source):
    if source.startswith(("http://", "https://")):
        req = urllib.request.Request(source, headers={"User-Agent": "mini-llm"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.read().decode("utf-8-sig")
    return Path(source).read_text(encoding="utf-8-sig")


def nettoyer(texte):
    debut = re.search(r"\*\*\* ?START OF.*?\*\*\*", texte)
    fin = re.search(r"\*\*\* ?END OF", texte)
    if debut and fin:
        texte = texte[debut.end():fin.start()]
    texte = texte.replace("\r\n", "\n")
    texte = re.sub(r"[ \t]+\n", "\n", texte)
    texte = re.sub(r"\n{3,}", "\n\n", texte)
    return texte.strip() + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="+", help="fichiers texte ou URL")
    args = p.parse_args()

    texte = "\n\n".join(nettoyer(lire(s)) for s in args.sources)
    DATA.mkdir(exist_ok=True)
    (DATA / "corpus.txt").write_text(texte, encoding="utf-8")
    print(f"{len(texte):,} caractères, {len(set(texte))} symboles distincts -> data/corpus.txt")


if __name__ == "__main__":
    main()
