"""
Les trois familles de réseaux, toutes initialisées au hasard (PyTorch). Entrée : le texte d'origine encodé
(textproc / prep). Sorties : moyenne et log-variance des deux cibles latentes (V, A) + les 214 mesures fournies
(tâches auxiliaires).

The present code is developed during a contest called « HI!CKATHON » organized at the request of
HEC Paris and Institut Polytechnique de Paris, in the context of the Hi! PARIS Center. License: LGPL v3.

* Famille A, NgramNet : sac de mots, de bigrammes et trigrammes hachés et de sous-mots (n-grammes de caractères)
  à la fastText, puis petit MLP. Capte les négations (« pas bon »), tournures parlementaires, mots rares.
* Famille B, CnnNet : mots + CNN de caractères par mot, puis convolutions de largeurs 1, 2, 3, 5 sur la phrase,
  pooling max + moyenne, multi-tâches.
* Famille C, HierNet : chaque morceau de 120 mots est encodé (GRU bidirectionnel + attention) et noté ; la
  prédiction du discours est la moyenne des notes des morceaux pondérée par leur nombre de mots, exactement la
  structure « chunks_weighted_mean » des cibles.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import CHAR_BUCKETS


class WordRep(nn.Module):
    """Représentation d'un mot : plongement du mot (appris) + sous-mots.
    sub='ngram' : moyenne des n-grammes de caractères hachés (table char_ngrams, V x 24, -1 = vide) ;
    sub='cnn'   : CNN sur les caractères (table char_ids, V x 16, 0 = vide), max-pooling."""

    def __init__(self, n_vocab, dim, sub, char_ngrams=None, char_ids=None, char_dim=48):
        super().__init__()
        self.sub = sub
        self.word = nn.Embedding(n_vocab, dim, padding_idx=0)
        if sub == "ngram":
            self.register_buffer("grams", torch.as_tensor(char_ngrams, dtype=torch.long) + 1)
            self.gram = nn.Embedding(CHAR_BUCKETS + 1, dim, padding_idx=0)
            self.out_dim = dim
        else:
            self.register_buffer("chars", torch.as_tensor(char_ids, dtype=torch.long))
            self.char = nn.Embedding(int(char_ids.max()) + 1, 32, padding_idx=0)
            self.conv = nn.Conv1d(32, char_dim, 3, padding=1)
            self.out_dim = dim + char_dim
        for e in (self.word, getattr(self, "gram", None)):
            if e is not None:
                nn.init.normal_(e.weight, 0, 0.05)

    def forward(self, uniq):
        """uniq : identifiants des mots distincts du lot -> (U, out_dim)."""
        w = self.word(uniq)
        if self.sub == "ngram":
            g = self.grams[uniq]
            n = (g > 0).sum(1, keepdim=True).clamp(min=1)
            return w + self.gram(g).sum(1) / n
        c = self.chars[uniq]
        h = self.conv(self.char(c).transpose(1, 2))
        h = h.masked_fill((c == 0).unsqueeze(1), -1e4).amax(2)
        h = torch.where(h < -1e3, torch.zeros_like(h), h)
        return torch.cat([w, F.gelu(h)], 1)


class Heads(nn.Module):
    """Moyenne (2), log-variance (2) des cibles latentes et 214 mesures auxiliaires."""

    def __init__(self, d_in, hidden, n_aux, drop=0.1):
        super().__init__()
        self.body = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(drop))
        self.mu, self.lv, self.aux = nn.Linear(hidden, 2), nn.Linear(hidden, 2), nn.Linear(hidden, n_aux)

    def forward(self, h):
        z = self.body(h)
        return self.mu(z), self.lv(z).clamp(-6, 4), self.aux(z)


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).float()
    return (x * m).sum(1) / m.sum(1).clamp(min=1)


class NgramNet(nn.Module):
    """Famille A."""

    def __init__(self, n_vocab, n_aux, char_ngrams, ngram_buckets, dim=64, hidden=256, **_):
        super().__init__()
        self.rep = WordRep(n_vocab, dim, "ngram", char_ngrams=char_ngrams)
        self.ngram = nn.Embedding(ngram_buckets + 1, dim, padding_idx=0)
        nn.init.normal_(self.ngram.weight, 0, 0.05)
        self.heads = Heads(3 * dim, hidden, n_aux)

    def forward(self, b):
        tok = b["tok"]
        x = self.rep(b["uniq"])[b["inv"]]
        h = torch.cat([masked_mean(x, tok > 0), masked_mean(self.ngram(b["bi"]), b["bi"] > 0),
                       masked_mean(self.ngram(b["tri"]), b["tri"] > 0)], 1)
        return self.heads(h)


class CnnNet(nn.Module):
    """Famille B."""

    def __init__(self, n_vocab, n_aux, char_ids, dim=128, char_dim=48, channels=256, kernels=(1, 2, 3, 5),
                 hidden=256, **_):
        super().__init__()
        self.rep = WordRep(n_vocab, dim, "cnn", char_ids=char_ids, char_dim=char_dim)
        self.drop = nn.Dropout(0.1)
        self.convs = nn.ModuleList(nn.Conv1d(self.rep.out_dim, channels, k, padding=k // 2) for k in kernels)
        self.heads = Heads(2 * channels * len(kernels), hidden, n_aux)

    def forward(self, b):
        tok = b["tok"]; mask = tok > 0
        x = self.drop(self.rep(b["uniq"])[b["inv"]]).transpose(1, 2)
        pools = []
        for conv in self.convs:
            h = F.gelu(conv(x))[:, :, :tok.shape[1]]
            pools.append(h.masked_fill(~mask.unsqueeze(1), -1e4).amax(2))
            pools.append((h * mask.unsqueeze(1)).sum(2) / mask.sum(1, keepdim=True).clamp(min=1))
        return self.heads(torch.cat(pools, 1))


class HierNet(nn.Module):
    """Famille C : morceau -> note ; discours = moyenne des notes pondérée par les mots des morceaux."""

    def __init__(self, n_vocab, n_aux, char_ngrams, dim=96, hidden=160, **_):
        super().__init__()
        self.rep = WordRep(n_vocab, dim, "ngram", char_ngrams=char_ngrams)
        self.gru = nn.GRU(dim, hidden, batch_first=True, bidirectional=True)
        self.att = nn.Linear(2 * hidden, 1)
        self.chunk_mu = nn.Sequential(nn.LayerNorm(2 * hidden), nn.Linear(2 * hidden, hidden), nn.GELU(),
                                      nn.Linear(hidden, 2))
        self.heads = Heads(2 * hidden, 256, n_aux)

    def forward(self, b):
        ctok = b["ctok"]; mask = ctok > 0
        x = self.rep(b["uniq"])[b["cinv"]]
        h, _ = self.gru(x)
        a = self.att(h).squeeze(-1).masked_fill(~mask, -1e4).softmax(1)
        c = (a.unsqueeze(-1) * h).sum(1)                                    # (morceaux, 2h)
        w = b["cw"].float().unsqueeze(1)
        nb = b["tok"].shape[0]
        tot = torch.zeros(nb, 1, device=c.device).index_add_(0, b["cspk"], w)
        speech = torch.zeros(nb, c.shape[1], device=c.device).index_add_(0, b["cspk"], c * w) / tot
        mu_c = self.chunk_mu(c)
        mu = torch.zeros(nb, 2, device=c.device).index_add_(0, b["cspk"], mu_c * w) / tot
        _, lv, aux = self.heads(speech)
        return mu, lv, aux


def build(kind, **kw):
    return {"ngram": NgramNet, "cnn": CnnNet, "hier": HierNet}[kind](**kw)
