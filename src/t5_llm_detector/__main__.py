"""Track 5 speech-level AI detector: command line.

    python -m src.t5_llm_detector presets                                   # generators, scorers, encoders
    python -m src.t5_llm_detector generate --generator qwen7b --n-per-lang 500
    python -m src.t5_llm_detector perplexity --scorer qwen1.5b              # + Binoculars (2 models)
    python -m src.t5_llm_detector train --detector tfidf_lr                 # CPU, ~2 min
    python -m src.t5_llm_detector train --detector embed_lr --encoder xlmr  # GPU advised
    python -m src.t5_llm_detector train --detector finetune --encoder mdeberta --no-per-lang --epochs 3
    python -m src.t5_llm_detector compare                                   # reports/t5_detector/index.html
    python -m src.t5_llm_detector bundle | pack | unpack <zip>              # to Colab and back (COLAB.md)

Slow steps log to reports/t5_detector/logs/<step>_<name>.log, a training run to its own
reports/t5_detector/runs/<run>/run.log (see config.py for the full layout).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.common.runlog import tee_log  # noqa: E402
from src.t5_llm_detector import config as K  # noqa: E402


def _presets() -> None:
    print("Generators (--generator; any Hugging Face id also works):")
    for k, s in K.GENERATORS.items():
        print(f"  {k:<11} {s.model_id:<40} {'4-bit ' if s.load_in_4bit else ''}{s.note}")
    print("\nPerplexity scorers (--scorer): observer / performer for Binoculars")
    for k, (b, i) in K.SCORERS.items():
        print(f"  {k:<11} {b} / {i}")
    print("\nEncoders (--encoder, for embed_lr / finetune):")
    for k, s in K.ENCODERS.items():
        print(f"  {k:<11} {s.model_id:<55} langs {'+'.join(s.langs)}  {s.note}")
    print("\nDetectors (--detector):")
    for k, v in K.DETECTORS.items():
        print(f"  {k:<19} {v}")
    from src.t5_llm_detector.data import available_generators
    print(f"\nParaphrase caches found: {available_generators() or 'none'}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("presets")

    g = sub.add_parser("generate", help="AI versions of real pre-2022 speeches (GPU)")
    g.add_argument("--generator", default="qwen3b", help=f"{list(K.GENERATORS)} or a Hugging Face id")
    g.add_argument("--n-per-lang", type=int, default=500)
    g.add_argument("--tasks", nargs="+", default=["rewrite", "polish", "draft"], choices=list(K.TASKS))
    g.add_argument("--batch", type=int, default=8)
    g.add_argument("--temperature", type=float, default=0.7)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--long", action="store_true",
                   help=f"originals of {K.LONG_WORDS[0]}-{K.LONG_WORDS[1]} words (added to the same cache)")
    g.add_argument("--words", nargs=2, type=int, default=None, metavar=("MIN", "MAX"),
                   help=f"length range of the originals (default {K.DEFAULT_WORDS[0]} {K.DEFAULT_WORDS[1]})")
    g.add_argument("--load-in-4bit", action="store_true", help="force 4-bit (CUDA)")
    g.add_argument("--offline", action="store_true", help="cached models only, no download")

    p = sub.add_parser("perplexity", help="perplexity, burstiness, Binoculars of sampled speeches (GPU)")
    p.add_argument("--scorer", default="qwen1.5b", help=f"{list(K.SCORERS)} or a Hugging Face id")
    p.add_argument("--no-binoculars", action="store_true")
    p.add_argument("--per-cell", type=int, default=150, help="speeches per chamber x half-year")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--long", action="store_true",
                   help=f"real speeches and pairs of {K.LONG_WORDS[0]}-{K.LONG_WORDS[1]} words only (own cache)")
    p.add_argument("--offline", action="store_true")

    t = sub.add_parser("train", help="train + evaluate + apply one detector, write its run folder")
    t.add_argument("--detector", default="tfidf_lr", choices=list(K.DETECTORS))
    t.add_argument("--encoder", default="xlmr", help=f"{list(K.ENCODERS)} or a Hugging Face id")
    t.add_argument("--generators", nargs="+", default=["all"], help="paraphrase caches to use (default: all)")
    t.add_argument("--tasks", nargs="+", default=["all"])
    t.add_argument("--no-per-lang", action="store_true", help="one multilingual detector instead of one per language")
    t.add_argument("--long", action="store_true",
                   help=f"train and apply on speeches of {K.LONG_WORDS[0]}-{K.LONG_WORDS[1]} words only")
    t.add_argument("--speech-words", nargs=2, type=int, default=None, metavar=("MIN", "MAX"),
                   help="same as --long with your own range")
    t.add_argument("--max-words", type=int, default=None,
                   help="truncation of both sides (default 300, or the range's max with --long / --speech-words)")
    t.add_argument("--keep-stage", action="store_true", help="keep stage directions such as (Applause)")
    t.add_argument("--cv-folds", type=int, default=None, help="default 5 (3 for finetune)")
    t.add_argument("--epochs", type=int, default=3)
    t.add_argument("--lr", type=float, default=2e-5)
    t.add_argument("--batch-size", type=int, default=16)
    t.add_argument("--grad-accum", type=int, default=1)
    t.add_argument("--fpr", type=float, default=0.01)
    t.add_argument("--apply-max-per-cell", type=int, default=None,
                   help="real speeches scored per chamber x half-year (default: all for tf-idf, 2000 otherwise)")
    t.add_argument("--no-logo", action="store_true", help="skip leave-one-generator-out (default off for finetune)")
    t.add_argument("--no-mixture", action="store_true")
    t.add_argument("--no-crossings", action="store_true")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--tag", default="")

    sub.add_parser("compare", help="rebuild runs_log.csv and reports/t5_detector/index.html from the run folders")
    sub.add_parser("baselines", help="label-free CPU detectors (lexicon threshold, Poisson mixture) on all speeches")
    sub.add_parser("long", help="share of AI-like speeches among long speeches only, with a length sensitivity check")
    sub.add_parser("site", help="build the public web page (site/, GitHub Pages) from the EDA and detector outputs")

    sub.add_parser("bundle", help="local: zip code + speeches cache + caches for Colab (exports/)")
    k = sub.add_parser("pack", help="Colab: zip every output to bring back")
    k.add_argument("--out", type=Path, default=None, help="folder of the zip (default exports/, e.g. a Drive folder)")
    k.add_argument("--with-models", action="store_true", help="include fine-tuned weights (models/*/hf/, large)")
    k.add_argument("--runs", nargs="+", default=None, help="only these run folders (default: all)")
    u = sub.add_parser("unpack", help="local: put a Colab results zip back in place")
    u.add_argument("zip", type=Path)
    u.add_argument("--dry-run", action="store_true")
    u.add_argument("--merge", action="store_true",
                   help="merge a pairs file that exists on both sides (default: keep the Colab one apart)")
    args = ap.parse_args(argv)

    if args.step == "presets":
        _presets()
    elif args.step == "generate":
        from src.t5_llm_detector.generate import generate

        words = tuple(args.words) if args.words else K.LONG_WORDS if args.long else K.DEFAULT_WORDS
        cfg = K.GenConfig(args.generator, args.n_per_lang, tuple(args.tasks), words=words, batch=args.batch,
                          temperature=args.temperature, seed=args.seed)
        if args.load_in_4bit:
            K.GENERATORS[args.generator] = K.LMSpec(K.lm_spec(args.generator).model_id, load_in_4bit=True,
                                                     system_in_user=K.lm_spec(args.generator).system_in_user)
        log = f"generate_{K.lm_spec(args.generator).name}{'_long' if words == K.LONG_WORDS else ''}.log"
        with tee_log(K.LOGS_DIR / log, header=str(cfg)):
            generate(cfg, offline=args.offline)
    elif args.step == "perplexity":
        from src.t5_llm_detector.perplexity import perplexity

        with tee_log(K.LOGS_DIR / f"perplexity_{K.slug(args.scorer)}{'_long' if args.long else ''}.log"):
            perplexity(args.scorer, binoculars=not args.no_binoculars, per_cell=args.per_cell, batch=args.batch,
                       long=args.long, offline=args.offline)
    elif args.step == "train":
        from src.t5_llm_detector.report import train_run

        neural = not args.detector.startswith("tfidf")
        speech_words = tuple(args.speech_words) if args.speech_words else K.LONG_WORDS if args.long else None
        max_words = args.max_words or (speech_words[1] if speech_words else 300)
        cfg = K.TrainConfig(detector=args.detector, encoder=args.encoder, generators=tuple(args.generators),
                            tasks=tuple(args.tasks), per_lang=not args.no_per_lang, max_words=max_words,
                            speech_words=speech_words,
                            strip_stage=not args.keep_stage,
                            cv_folds=args.cv_folds or (3 if args.detector == "finetune" else 5),
                            epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, grad_accum=args.grad_accum,
                            fpr=args.fpr, apply_max_per_cell=args.apply_max_per_cell or (2000 if neural else None),
                            seed=args.seed, tag=args.tag)
        train_run(cfg, logo=not args.no_logo and args.detector != "finetune", mixture=not args.no_mixture,
                  crossings=not args.no_crossings)
    elif args.step == "compare":
        from src.t5_llm_detector.report import compare

        print(f"[report] {compare()}")
    elif args.step == "baselines":
        from src.t5_llm_detector.baselines import run as run_baselines

        with tee_log(K.LOGS_DIR / "baselines.log"):
            run_baselines()
    elif args.step == "long":
        from src.t5_llm_detector.long_speeches import run as run_long

        with tee_log(K.LOGS_DIR / "long.log"):
            run_long()
    elif args.step == "site":
        from src.t5_llm_detector.website import build

        build()
    elif args.step == "bundle":
        from src.t5_llm_detector.colab import bundle

        bundle()
    elif args.step == "pack":
        from src.t5_llm_detector.colab import pack

        pack(args.out, with_models=args.with_models, runs=args.runs)
    elif args.step == "unpack":
        from src.t5_llm_detector.colab import unpack

        unpack(args.zip, dry_run=args.dry_run, merge=args.merge)


if __name__ == "__main__":
    main()
