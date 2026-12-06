"""Tests du modèle : python -m unittest discover tests"""

import math
import unittest

import torch

from mini_llm import GPT, GPTConfig, CharTokenizer


def petit_modele(**kw):
    cfg = GPTConfig(vocab_size=11, block_size=16, n_layer=2, n_head=2, n_embd=32, dropout=0.0, **kw)
    torch.manual_seed(0)
    return GPT(cfg).eval()


class TestTokenizer(unittest.TestCase):
    def test_aller_retour(self):
        texte = "Été, à l'œil nu !"
        tok = CharTokenizer.from_text(texte)
        self.assertEqual(tok.decode(tok.encode(texte)), texte)
        self.assertEqual(tok.vocab_size, len(set(texte)))


class TestGPT(unittest.TestCase):
    def test_dimensions(self):
        m = petit_modele()
        x = torch.randint(0, 11, (3, 16))
        logits, loss = m(x, x)
        self.assertEqual(logits.shape, (3, 16, 11))
        self.assertEqual(loss.shape, ())

    def test_perte_initiale_proche_de_log_vocab(self):
        # Poids petits à l'initialisation : la loi prédite est presque uniforme.
        # (Cibles tirées indépendamment de l'entrée : avec les poids partagés,
        # le modèle initial favorise légèrement le jeton qu'il vient de lire.)
        m = petit_modele()
        g = torch.Generator().manual_seed(1)
        x = torch.randint(0, 11, (64, 16), generator=g)
        y = torch.randint(0, 11, (64, 16), generator=g)
        _, loss = m(x, y)
        self.assertAlmostEqual(loss.item(), math.log(11), delta=0.1)

    def test_causalite(self):
        # Modifier le jeton t ne doit rien changer aux sorties avant t.
        m = petit_modele()
        x = torch.randint(0, 11, (1, 16))
        y = x.clone()
        y[0, 10] = (x[0, 10] + 1) % 11
        a, _ = m(x)
        b, _ = m(y)
        self.assertTrue(torch.allclose(a[0, :10], b[0, :10], atol=1e-6))
        self.assertFalse(torch.allclose(a[0, 10:], b[0, 10:], atol=1e-6))

    def test_poids_partages(self):
        m = petit_modele()
        self.assertIs(m.head.weight, m.tok_emb.weight)

    def test_surapprend_une_phrase(self):
        # Sur un seul exemple, la perte doit tomber près de zéro.
        m = petit_modele()
        m.train()
        x = torch.randint(0, 11, (1, 16))
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        for _ in range(200):
            _, loss = m(x[:, :-1], x[:, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.assertLess(loss.item(), 0.05)

    def test_generation(self):
        m = petit_modele()
        g = torch.Generator().manual_seed(0)
        out = m.generate(torch.zeros(1, 1, dtype=torch.long), 30, generator=g)
        self.assertEqual(out.shape, (1, 31))
        self.assertTrue(((out >= 0) & (out < 11)).all())


if __name__ == "__main__":
    unittest.main()
