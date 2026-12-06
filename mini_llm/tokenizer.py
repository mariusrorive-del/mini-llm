"""Tokeniseur au niveau des caractères.

Chaque caractère distinct du corpus reçoit un entier. C'est le tokeniseur le
plus simple possible : le vocabulaire est petit (une centaine de symboles pour
un texte français), mais les séquences sont longues.
"""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)
