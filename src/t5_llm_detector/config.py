"""Every tunable choice of the track 5 detector: which LLM writes the AI side of the dataset, which model
scores perplexity, which detector discriminates, and where everything is written.

Presets are short names for the CLI (`--generator qwen7b`, `--detector embed_lr --embedder xlmr`); any
Hugging Face model id is accepted in their place. Sizes are chosen for a free Colab T4 (16 GB, fp16, no
bf16): up to 3-4B in fp16, 7-8B in 4-bit (bitsandbytes).

Paths
    artifacts/t5_detector/paraphrases/<generator>.parquet   labelled pairs (human / AI), one file per generator
    artifacts/t5_detector/perplexity_<scorer>.parquet       perplexity (+ Binoculars) of sampled speeches
    artifacts/t5_detector/embeddings/                       frozen-encoder embeddings (cache)
    reports/t5_detector/logs/<step>_<name>.log              logs of the slow steps (generate, perplexity)
    reports/t5_detector/runs/<run>/                         one folder per trained detector:
        run.log, config.json, metrics.json, index.html, NN_*.png/.csv, web_data.json, models/
    reports/t5_detector/runs_log.csv                        one line per run (metrics), compared in
    reports/t5_detector/index.html                          the comparison page
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.common import config as C

# ------------------------------------------------------------------ paths ---
ARTIFACTS = C.ARTIFACTS_DIR / "t5_detector"
PARAPHRASE_DIR = ARTIFACTS / "paraphrases"
EMBED_CACHE = ARTIFACTS / "embeddings"
RESULTS_DIR = C.REPORTS_DIR / "t5_detector"
RUNS_DIR = RESULTS_DIR / "runs"
LOGS_DIR = RESULTS_DIR / "logs"
RUNS_LOG = RESULTS_DIR / "runs_log.csv"
LEGACY_PARAPHRASES = C.ARTIFACTS_DIR / "t5_ai_paraphrases.parquet"   # first version (Qwen2.5-0.5B), still read

SOURCES = ["assemblee", "senat", "us_congress"]
LANG = {"assemblee": "fr", "senat": "fr", "us_congress": "en"}
TRAIN_YEARS = (2016, 2021)        # human speeches used as originals / for calibration (before ChatGPT)
CHATGPT = "2022-11-30"


def slug(name: str) -> str:
    """'Qwen/Qwen2.5-7B-Instruct' -> 'qwen2.5-7b-instruct' (file-name safe)."""
    return re.sub(r"[^a-z0-9.]+", "-", name.split("/")[-1].lower()).strip("-")


# ------------------------------------------------------------- generators ---
@dataclass
class LMSpec:
    """A causal LM used to generate (instruct) or to score perplexity."""

    model_id: str
    load_in_4bit: bool = False        # bitsandbytes nf4 (CUDA only): 7-8B models on a T4
    system_in_user: bool = False      # chat template without a system role (Mistral, Gemma): merge it
    max_new_tokens: int = 800
    note: str = ""

    @property
    def name(self) -> str:
        return slug(self.model_id)


GENERATORS = {
    "qwen0.5b": LMSpec("Qwen/Qwen2.5-0.5B-Instruct", note="first version, runs on a laptop"),
    "qwen1.5b": LMSpec("Qwen/Qwen2.5-1.5B-Instruct"),
    "qwen3b": LMSpec("Qwen/Qwen2.5-3B-Instruct", note="fp16 on a T4 (~7 GB)"),
    "qwen7b": LMSpec("Qwen/Qwen2.5-7B-Instruct", load_in_4bit=True, note="on a T4 (~6 GB), best FR + EN"),
    "phi3.5": LMSpec("microsoft/Phi-3.5-mini-instruct", note="3.8B fp16, another model family"),
    "mistral7b": LMSpec("mistralai/Mistral-7B-Instruct-v0.3", load_in_4bit=True, system_in_user=True,
                        note="gated on the Hub (accept the licence, HF_TOKEN)"),
    "llama8b": LMSpec("meta-llama/Llama-3.1-8B-Instruct", load_in_4bit=True,
                      note="gated on the Hub (accept the licence, HF_TOKEN)"),
    "gemma2-2b": LMSpec("google/gemma-2-2b-it", system_in_user=True, note="gated on the Hub"),
}

# Perplexity scorers. Binoculars (Hans et al., ICML 2024) needs an observer / performer pair sharing a
# tokenizer: a base model and its instruct version.
SCORERS = {
    "qwen0.5b": ("Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-0.5B-Instruct"),
    "qwen1.5b": ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct"),
    "qwen3b": ("Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-3B-Instruct"),
}


def lm_spec(name: str) -> LMSpec:
    """Preset name or raw Hugging Face id."""
    return GENERATORS.get(name) or LMSpec(name)


# --------------------------------------------------------------- encoders ---
@dataclass
class EncoderSpec:
    """A frozen (embed_lr) or fine-tuned (finetune) transformer encoder."""

    model_id: str
    prefix: str = ""                  # e5 models expect "query: " / "passage: "
    max_length: int = 384
    fp16_ok: bool = True              # DeBERTa-v3 overflows in fp16: keep fp32
    langs: tuple = ("en", "fr")
    note: str = ""

    @property
    def name(self) -> str:
        return slug(self.model_id)


ENCODERS = {
    "xlmr": EncoderSpec("FacebookAI/xlm-roberta-base", note="multilingual MLM encoder: style more than topic"),
    "xlmr-large": EncoderSpec("FacebookAI/xlm-roberta-large", max_length=256, note="fine-tune only, T4 batch 8"),
    "mdeberta": EncoderSpec("microsoft/mdeberta-v3-base", fp16_ok=False, note="strong multilingual fine-tuning"),
    "e5": EncoderSpec("intfloat/multilingual-e5-base", prefix="query: ", note="multilingual sentence embeddings"),
    "mpnet-multi": EncoderSpec("sentence-transformers/paraphrase-multilingual-mpnet-base-v2"),
    "bert": EncoderSpec("bert-base-uncased", langs=("en",), note="English only (cached locally)"),
    "minilm": EncoderSpec("sentence-transformers/all-MiniLM-L6-v2", max_length=256, langs=("en",),
                          note="English only, fast (cached locally)"),
    "camembert": EncoderSpec("almanach/camembert-base", langs=("fr",), note="French only"),
    "roberta": EncoderSpec("FacebookAI/roberta-base", langs=("en",), note="English only"),
}


def encoder_spec(name: str) -> EncoderSpec:
    return ENCODERS.get(name) or EncoderSpec(name)


DETECTORS = {
    "tfidf_lr": "char 2-5-gram TF-IDF + logistic regression (from scratch, seconds on CPU)",
    "tfidf_word_char_lr": "word 1-2-gram + char 2-5-gram TF-IDF + logistic regression",
    "embed_lr": "frozen transformer encoder (mean pooling) + logistic regression",
    "finetune": "transformer encoder fine-tuned end to end (GPU)",
}


# ------------------------------------------------------------------ tasks ---
# How the AI version is produced. Real AI use ranges from a light edit to a full draft, so the dataset mixes
# them; the detector is evaluated per task (a light polish is much harder to detect than a draft).
SYSTEM = {
    "en": ("You are a speechwriter for a member of the US Congress. You answer with the speech text only, written "
           "in the first person, as the member will say it: no title, no preface, no comment."),
    "fr": ("Vous êtes la plume d'un parlementaire français. Vous répondez uniquement par le texte de l'intervention, "
           "à la première personne, tel que le parlementaire le prononcera : ni titre, ni préambule, ni commentaire."),
}
TASKS = {
    "rewrite": {
        "en": "Rewrite this floor statement for the member to deliver. Same facts and positions, about {n} words.\n\n{text}",
        "fr": ("Réécrivez cette intervention pour que le parlementaire la prononce en séance. Mêmes faits et mêmes "
               "positions, environ {n} mots, en français.\n\n{text}"),
    },
    "polish": {
        "en": ("Lightly edit this floor statement: fix the flow and make it more polished, but keep the member's "
               "words, facts and structure as much as possible. About {n} words.\n\n{text}"),
        "fr": ("Retouchez légèrement cette intervention : améliorez la fluidité et le style, mais gardez autant que "
               "possible les mots, les faits et la structure du parlementaire. Environ {n} mots, en français.\n\n{text}"),
    },
    "draft": {
        "en": ("Write a floor statement of about {n} words for the member, starting from these notes on what they "
               "want to say:\n\n{notes}"),
        "fr": ("Rédigez une intervention d'environ {n} mots pour le parlementaire, à partir de ces notes sur ce qu'il "
               "veut dire :\n\n{notes}"),
    },
}


# -------------------------------------------------------------------- run ---
# Speech lengths in words. The texts of the dataset stop at ~420 words (99th percentile 320-370), so "long"
# is the top quarter of the prepared speeches.
DEFAULT_WORDS = (120, 350)
LONG_WORDS = (250, 450)


@dataclass
class GenConfig:
    generator: str = "qwen3b"
    n_per_lang: int = 500             # originals per language (balanced over chambers)
    tasks: tuple = ("rewrite", "polish", "draft")
    words: tuple = DEFAULT_WORDS      # length of the originals (prepared speeches); LONG_WORDS with --long
    batch: int = 8
    temperature: float = 0.7
    top_p: float = 0.9
    seed: int = 0


@dataclass
class TrainConfig:
    detector: str = "tfidf_lr"
    encoder: str = "xlmr"             # embed_lr / finetune only
    generators: tuple = ("all",)      # paraphrase caches used ("all" = every cache found)
    tasks: tuple = ("all",)
    per_lang: bool = True             # one detector per language (finetune: False = one multilingual model)
    max_words: int = 300              # both sides truncated to the same length (length is not a feature)
    strip_stage: bool = True          # remove "(Applaudissements)", "[Laughter]"... (absent from AI text)
    cv_folds: int = 5                 # GroupKFold by original speech (a speech and its AI versions never split)
    C_reg: float = 2.0                # logistic regression
    # fine-tuning
    epochs: int = 3
    lr: float = 2e-5
    batch_size: int = 16
    grad_accum: int = 1
    # application to real speeches
    fpr: float = 0.01                 # threshold = this false-positive rate on held-out 2016-21 human speeches
    apply_words: tuple = DEFAULT_WORDS
    # length range of the speeches, on both sides: human originals of the pairs at training AND real speeches
    # at application (None = every pair, real speeches of `apply_words`). --long = LONG_WORDS
    speech_words: tuple | None = None
    apply_max_per_cell: int | None = None   # cap per chamber x half-year (neural detectors: e.g. 2000)
    seed: int = 0
    tag: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def run_name(self) -> str:
        det = self.detector if self.detector.startswith("tfidf") else f"{self.detector}-{encoder_spec(self.encoder).name}"
        gens = "+".join(short_generator(g) for g in self.generator_names()) or "all"
        tasks = "" if "all" in self.tasks else "_" + "+".join(self.tasks)
        lang = "" if self.per_lang else "_multi"
        words = f"_w{self.speech_words[0]}-{self.speech_words[1]}" if self.speech_words else ""
        return f"{det}__{gens}{tasks}{lang}{words}" + (f"_{self.tag}" if self.tag else "")

    def generator_names(self) -> list[str]:
        """Cache names this run trains on: "all" = every paraphrase cache found NOW (so the run name says which
        generators it really saw, and two Colab sessions with different generators never share a folder)."""
        if "all" in self.generators:
            from .data import available_generators

            return available_generators()
        return sorted(lm_spec(g).name for g in self.generators)

    @property
    def run_dir(self) -> Path:
        return RUNS_DIR / self.run_name

    def save(self, path: Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=list))


def short_generator(name: str) -> str:
    """qwen2.5-3b-instruct -> qwen2.5-3b (for run names)."""
    return slug(name).removesuffix("-instruct").removesuffix("-it")


def paraphrase_path(generator: str) -> Path:
    return PARAPHRASE_DIR / f"{lm_spec(generator).name}.parquet"
