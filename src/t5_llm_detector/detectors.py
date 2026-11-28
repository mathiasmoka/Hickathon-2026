"""The discriminators (human = 0, AI = 1). Same interface for all:

    det = make_detector(cfg)        # from TrainConfig.detector / .encoder
    det.fit(texts, y); det.predict_proba(texts) -> P(AI) per text
    det.save(dir); load_detector(dir)

| name | features | trained | hardware |
|---|---|---|---|
| tfidf_lr | char 2-5-grams | logistic regression, from scratch | CPU, seconds |
| tfidf_word_char_lr | word 1-2 + char 2-5-grams | logistic regression, from scratch | CPU, seconds |
| embed_lr | frozen encoder, mean-pooled last layer | logistic regression on top | GPU advised |
| finetune | encoder + classification head | end to end (AdamW, linear warm-up) | GPU (T4: base models) |
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import config as K


class TfidfLR:
    kind = "tfidf_lr"

    def __init__(self, C_reg: float = 2.0, words: bool = False, seed: int = 0):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline, make_union

        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                               max_features=200_000)
        feats = make_union(char, TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=3, sublinear_tf=True,
                                                 max_features=100_000)) if words else char
        self.kind = "tfidf_word_char_lr" if words else "tfidf_lr"
        self.pipe = make_pipeline(feats, LogisticRegression(C=C_reg, max_iter=3000, class_weight="balanced",
                                                            random_state=seed))

    def fit(self, texts, y):
        self.pipe.fit(list(texts), np.asarray(y))
        return self

    def predict_proba(self, texts, chunk: int = 20_000) -> np.ndarray:
        """By chunks: the char n-gram matrix of ~100k speeches at once would not fit in Colab's 12 GB of RAM."""
        texts = list(texts)
        if not texts:
            return np.zeros(0)
        return np.concatenate([self.pipe.predict_proba(texts[i:i + chunk])[:, 1]
                               for i in range(0, len(texts), chunk)])

    def top_features(self, k: int = 25) -> dict[str, list[str]]:
        """Most AI-like and most human-like n-grams (explainability)."""
        vec, lr = self.pipe[0], self.pipe[-1]
        names = vec.get_feature_names_out()
        order = np.argsort(lr.coef_[0])
        return {"ai": [str(n) for n in names[order[::-1][:k]]], "human": [str(n) for n in names[order[:k]]]}

    def save(self, out: Path) -> None:
        import joblib

        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipe, out / "detector.joblib", compress=3)   # plain sklearn: joblib.load(...).predict_proba
        (out / "meta.json").write_text(json.dumps({"kind": self.kind}))


# ---------------------------------------------------------------- encoder ---
class Encoder:
    """Frozen transformer, mean-pooled last hidden layer, L2-normalised. Memoises the texts it embeds during
    training (cross-validation re-uses the same texts)."""

    def __init__(self, spec: K.EncoderSpec, batch: int = 32):
        self.spec, self.batch = spec, batch
        self._tok = self._model = None
        self._memo: dict[str, np.ndarray] = {}

    def _load(self):
        if self._model is None:
            import torch
            from transformers import AutoModel, AutoTokenizer

            from .lm import device_and_dtype, resolve

            self.device, _ = device_and_dtype()
            path = resolve(self.spec.model_id)
            self._tok = AutoTokenizer.from_pretrained(path)
            self._model = AutoModel.from_pretrained(path).to(self.device).eval()
            self._amp = self.device == "cuda" and self.spec.fp16_ok
            self._torch = torch
            print(f"[t5 embed] {self.spec.model_id} on {self.device}{' (fp16 autocast)' if self._amp else ''}")

    def embed(self, texts, memo: bool = False) -> np.ndarray:
        texts = list(texts)
        todo = [t for t in dict.fromkeys(texts) if t not in self._memo] if memo else texts
        vecs = self._embed(todo) if todo else np.zeros((0, 1), np.float32)
        if not memo:
            return vecs
        self._memo.update(zip(todo, vecs))
        return np.stack([self._memo[t] for t in texts])

    def _embed(self, texts: list[str]) -> np.ndarray:
        self._load()
        torch = self._torch
        order = np.argsort([len(t) for t in texts])
        out, t0 = [None] * len(texts), time.time()
        for i in range(0, len(texts), self.batch):
            idx = order[i:i + self.batch]
            enc = self._tok([self.spec.prefix + texts[j] for j in idx], padding=True, truncation=True,
                            max_length=self.spec.max_length, return_tensors="pt").to(self.device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self._amp):
                h = self._model(**enc).last_hidden_state.float()
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1)
            v = torch.nn.functional.normalize(v, dim=-1).cpu().numpy()
            for j, row in zip(idx, v):
                out[j] = row
            if (i // self.batch) % 200 == 199:
                print(f"[t5 embed] {i + len(idx):,}/{len(texts):,} texts, {time.time() - t0:.0f}s", flush=True)
        return np.stack(out).astype(np.float32)


class EmbedLR:
    kind = "embed_lr"

    def __init__(self, spec: K.EncoderSpec, C_reg: float = 1.0, encoder: Encoder | None = None, seed: int = 0):
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self.spec = spec
        self.encoder = encoder or Encoder(spec)          # shared across folds: embeddings computed once
        self.head = make_pipeline(StandardScaler(), LogisticRegression(C=C_reg, max_iter=3000, class_weight="balanced",
                                                                       random_state=seed))

    def fit(self, texts, y):
        self.head.fit(self.encoder.embed(texts, memo=True), np.asarray(y))
        return self

    def predict_proba(self, texts, memo: bool = False) -> np.ndarray:
        return self.head.predict_proba(self.encoder.embed(texts, memo=memo))[:, 1]

    def save(self, out: Path) -> None:
        import joblib

        out.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.head, out / "head.joblib", compress=3)
        (out / "meta.json").write_text(json.dumps({"kind": self.kind, "encoder": self.spec.__dict__}))


# -------------------------------------------------------------- fine-tune ---
class FineTune:
    kind = "finetune"

    def __init__(self, spec: K.EncoderSpec, epochs: int = 3, lr: float = 2e-5, batch_size: int = 16,
                 grad_accum: int = 1, seed: int = 0):
        self.spec, self.epochs, self.lr = spec, epochs, lr
        self.batch_size, self.grad_accum, self.seed = batch_size, grad_accum, seed
        self.model = self.tok = None

    def _setup(self, model_id: str):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        from .lm import device_and_dtype, resolve

        self.device, _ = device_and_dtype()
        model_id = resolve(model_id)
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id, num_labels=2).to(self.device)
        self.amp = self.device == "cuda" and self.spec.fp16_ok
        self.torch = torch

    def _batch(self, texts):
        return self.tok([self.spec.prefix + t for t in texts], padding=True, truncation=True,
                        max_length=self.spec.max_length, return_tensors="pt").to(self.device)

    def fit(self, texts, y):
        from transformers import get_linear_schedule_with_warmup

        self._setup(self.spec.model_id)
        torch = self.torch
        torch.manual_seed(self.seed)
        texts, y = list(texts), np.asarray(y, dtype=np.int64)
        w = torch.tensor(len(y) / (2 * np.bincount(y, minlength=2).clip(min=1)), dtype=torch.float32,
                         device=self.device)
        loss_fn = torch.nn.CrossEntropyLoss(weight=w)          # several AI versions per human: re-balanced
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=0.01)
        steps = int(np.ceil(len(y) / self.batch_size / self.grad_accum)) * self.epochs
        sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        rng = np.random.default_rng(self.seed)
        self.model.train()
        t0, step = time.time(), 0
        for ep in range(self.epochs):
            perm, run = rng.permutation(len(y)), []
            for b, i in enumerate(range(0, len(y), self.batch_size)):
                idx = perm[i:i + self.batch_size]
                enc = self._batch([texts[j] for j in idx])
                with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                    logits = self.model(**enc).logits
                loss = loss_fn(logits.float(), torch.as_tensor(y[idx], device=self.device)) / self.grad_accum
                scaler.scale(loss).backward()
                if (b + 1) % self.grad_accum == 0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    scaler.step(opt)
                    scaler.update()
                    opt.zero_grad(set_to_none=True)
                    sched.step()
                    step += 1
                run.append(loss.item() * self.grad_accum)
                if step and step % 50 == 0 and (b + 1) % self.grad_accum == 0:
                    print(f"[t5 ft] epoch {ep + 1}/{self.epochs} step {step}/{steps} loss {np.mean(run[-50:]):.4f} "
                          f"({time.time() - t0:.0f}s)", flush=True)
            print(f"[t5 ft] epoch {ep + 1} done, mean loss {np.mean(run):.4f}")
        self.model.eval()
        return self

    def predict_proba(self, texts, batch: int = 64) -> np.ndarray:
        torch = self.torch
        texts = list(texts)
        order = np.argsort([len(t) for t in texts])
        out = np.empty(len(texts))
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                logits = self.model(**self._batch([texts[j] for j in idx])).logits.float()
            out[idx] = torch.softmax(logits, -1)[:, 1].cpu().numpy()
        return out

    def release(self) -> None:
        """Free GPU memory (between cross-validation folds)."""
        del self.model
        self.model = None
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()

    def save(self, out: Path) -> None:
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out / "hf")
        self.tok.save_pretrained(out / "hf")
        (out / "meta.json").write_text(json.dumps({"kind": self.kind, "encoder": self.spec.__dict__}))


# ---------------------------------------------------------------- factory ---
def make_detector(cfg: K.TrainConfig, encoder: Encoder | None = None):
    if cfg.detector in ("tfidf_lr", "tfidf_word_char_lr"):
        return TfidfLR(cfg.C_reg, words=cfg.detector == "tfidf_word_char_lr", seed=cfg.seed)
    spec = K.encoder_spec(cfg.encoder)
    if cfg.detector == "embed_lr":
        return EmbedLR(spec, C_reg=1.0, encoder=encoder, seed=cfg.seed)
    if cfg.detector == "finetune":
        return FineTune(spec, cfg.epochs, cfg.lr, cfg.batch_size, cfg.grad_accum, cfg.seed)
    raise ValueError(f"unknown detector {cfg.detector!r}: {sorted(K.DETECTORS)}")


def load_detector(path: Path):
    """Load a saved detector folder (models/<lang>/)."""
    import joblib

    path = Path(path)
    meta = json.loads((path / "meta.json").read_text())
    if meta["kind"].startswith("tfidf"):
        det = TfidfLR.__new__(TfidfLR)
        det.kind, det.pipe = meta["kind"], joblib.load(path / "detector.joblib")
        return det
    spec = K.EncoderSpec(**{k: tuple(v) if k == "langs" else v for k, v in meta["encoder"].items()})
    if meta["kind"] == "embed_lr":
        det = EmbedLR(spec)
        det.head = joblib.load(path / "head.joblib")
        return det
    det = FineTune(spec)
    det._setup(str(path / "hf"))
    det.model.eval()
    return det
