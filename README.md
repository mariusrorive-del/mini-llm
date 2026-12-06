# Mini-LLM

Un petit modèle de langage de type GPT, codé et entraîné depuis zéro en PyTorch, pour comprendre comment fonctionne un transformeur. Le code tient en quelques centaines de lignes et s'entraîne sur un ordinateur portable, sans carte graphique.

## Principe

Le modèle lit une suite de caractères $x_1, \dots, x_T$ et donne, pour chaque position $t$, une loi de probabilité sur le caractère suivant. On l'entraîne en minimisant l'entropie croisée

$$\mathcal L = -\frac1T \sum_{t=1}^{T} \log p_\theta(x_{t+1} \mid x_1, \dots, x_t),$$

puis on génère du texte en tirant un caractère à la fois et en le rajoutant au contexte.

## Architecture

- **Tokeniseur** : un entier par caractère ([`mini_llm/tokenizer.py`](mini_llm/tokenizer.py)).
- **Plongements** : vecteur appris par caractère et par position.
- **Attention causale multi-têtes**, écrite à la main ([`mini_llm/model.py`](mini_llm/model.py)) :
  $\mathrm{softmax}\big(QK^\top/\sqrt d + M\big)\,V$, où le masque $M$ vaut $-\infty$ au-dessus de la diagonale, pour qu'une position ne voie pas le futur.
- **Blocs** : $x + \mathrm{Attn}(\mathrm{LN}(x))$ puis $x + \mathrm{MLP}(\mathrm{LN}(x))$, avec un MLP de largeur $4d$ et une activation GELU.
- **Sortie** : la matrice de sortie est celle des plongements (poids partagés).
- **Réglages par défaut** : 4 blocs, 4 têtes, dimension 128, contexte de 128 caractères, soit environ 0,8 million de paramètres.

L'entraînement ([`train.py`](train.py)) utilise AdamW, une montée du pas d'apprentissage puis une décroissance en cosinus, l'écrêtage du gradient et une validation sur les 10 % finaux du texte.

## Utilisation

Avec [uv](https://docs.astral.sh/uv/) :

```bash
uv sync
uv run prepare.py texte.txt          # ou l'URL d'un livre du projet Gutenberg
uv run train.py                      # une demi-heure environ sur CPU
uv run sample.py --prompt "Il était une fois" --tokens 500 --temperature 0.8
```

Sans uv : `pip install torch numpy`, puis `python` à la place de `uv run`.

`train.py --help` liste les réglages (taille du modèle, nombre d'étapes, pas d'apprentissage). Les pertes sont écrites dans `out/pertes.csv` et le meilleur modèle dans `out/ckpt.pt`.

## Tests

```bash
uv run python -m unittest discover tests
```

Les tests vérifient la causalité (modifier un caractère ne change pas les prédictions aux positions précédentes), la perte initiale proche de $\log(\text{taille du vocabulaire})$, le partage des poids, et que le modèle apprend par cœur une phrase isolée.

## Pour aller plus loin

- Tokeniseur BPE à la place des caractères.
- Comparer la perte de validation selon la taille du modèle.
- Cache des clés et valeurs pour accélérer la génération.

## Références

- A. Vaswani et al., *Attention Is All You Need*, 2017.
- A. Radford et al., *Language Models are Unsupervised Multitask Learners* (GPT-2), 2019.
