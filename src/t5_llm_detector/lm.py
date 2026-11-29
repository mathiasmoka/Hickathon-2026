"""Causal LMs: loading (CUDA / MPS / CPU, fp16, optional 4-bit), batched chat generation, token statistics
(log-perplexity, burstiness, Binoculars cross-perplexity).

Needs torch + transformers (+ bitsandbytes for 4-bit, CUDA only). Set HF_HUB_OFFLINE=1 (or pass --offline)
to use cached models only; on Colab, models are downloaded once into the HF cache.
"""
from __future__ import annotations

import os

import numpy as np

from .config import LMSpec


def device_and_dtype():
    import torch

    if torch.cuda.is_available():
        # bf16 only on GPUs that run it natively (Ampere+, compute capability >= 8). A T4 (7.5) reports bf16 as
        # "supported" in recent torch but emulates it, several times slower than fp16. T5_DTYPE=bf16|fp16 forces.
        forced = os.environ.get("T5_DTYPE", "").lower()
        native_bf16 = torch.cuda.get_device_capability()[0] >= 8
        bf16 = forced == "bf16" or (forced != "fp16" and native_bf16)
        return "cuda", (torch.bfloat16 if bf16 else torch.float16)
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


def resolve(model_id: str) -> str:
    """Local snapshot folder of a cached model when HF_HUB_OFFLINE=1 (some transformers versions still call
    the Hub while loading a tokenizer by id, even offline); the id itself otherwise."""
    if os.environ.get("HF_HUB_OFFLINE") == "1" and not os.path.isdir(model_id):
        from huggingface_hub import snapshot_download

        try:
            return snapshot_download(model_id, local_files_only=True)
        except Exception:
            return model_id
    return model_id


def load_causal(spec: LMSpec | str, offline: bool | None = None):
    """(tokenizer, model, device). `offline=True` forbids downloads (cached models only)."""
    if offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    spec = spec if isinstance(spec, LMSpec) else LMSpec(spec)
    device, dtype = device_and_dtype()
    path = resolve(spec.model_id)
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    kw = {"dtype": dtype}
    if spec.load_in_4bit and device == "cuda":
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
        kw["device_map"] = "auto"
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    else:
        if spec.load_in_4bit:
            print(f"[lm] 4-bit needs CUDA: loading {spec.model_id} in {dtype} on {device}")
        model = AutoModelForCausalLM.from_pretrained(path, **kw).to(device)
    model.eval()
    n = sum(p.numel() for p in model.parameters()) / 1e9
    print(f"[lm] {spec.model_id} on {device} ({dtype}, {'4-bit' if 'quantization_config' in kw else 'full'}, "
          f"{n:.2f}B params)")
    if device == "cuda":
        print(f"[lm] GPU memory allocated {torch.cuda.memory_allocated() / 2**30:.1f} GB")
    return tok, model, device


def chat_generate(tok, model, device, batch_messages: list[list[dict]], max_new_tokens: int,
                  temperature: float = 0.7, top_p: float = 0.9) -> list[str]:
    """One batch of chat completions (sampling), decoded without the prompt."""
    import torch

    enc = tok.apply_chat_template(batch_messages, add_generation_prompt=True, return_tensors="pt", padding=True,
                                  return_dict=True)
    enc = {k: v.to(model.device if hasattr(model, "device") else device) for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                             top_p=top_p, repetition_penalty=1.05, pad_token_id=tok.pad_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def token_stats(texts: list[str], tok, performer, device, observer=None, max_tokens: int = 256,
                batch: int = 8) -> np.ndarray:
    """Per text: [log-perplexity, burstiness, binoculars].

    log-perplexity = mean token NLL under `performer`; burstiness = its std across tokens; binoculars =
    log-perplexity / cross-perplexity, where cross-perplexity is the mean cross-entropy between the observer's
    and the performer's next-token distributions (Hans et al. 2024). Lower = more machine-like. NaN when no
    observer is given.
    """
    import torch

    def score_rows(idx):
        """Forward the batch once; then the full-vocabulary statistics ONE text at a time in fp32 (a single
        [tokens x vocab] table is ~150 MB for Qwen's 152k vocabulary; the whole batch at once was several GB)."""
        enc = tok([texts[j] for j in idx], return_tensors="pt", padding=True, truncation=True,
                  max_length=max_tokens).to(dev)
        with torch.no_grad():
            lp = performer(**enc).logits[:, :-1]
            lo = observer(**enc).logits[:, :-1].to(lp.device) if observer is not None else None
            target, mask = enc["input_ids"][:, 1:], enc["attention_mask"][:, 1:].bool()
            for r, j in enumerate(idx):
                m = mask[r]
                logp = torch.log_softmax(lp[r, m].float(), -1)                     # [tokens, vocab]
                nll = -logp.gather(1, target[r, m][:, None]).squeeze(1)
                out[j, 0] = nll.mean().item()
                out[j, 1] = nll.std(unbiased=False).item() if len(nll) > 1 else 0.0
                if lo is not None:
                    p_obs = torch.softmax(lo[r, m].float(), -1)
                    x_ent = -(p_obs * logp).sum(-1).mean().item()                 # cross-perplexity (log)
                    out[j, 2] = out[j, 0] / x_ent
                    del p_obs
                del logp
        del lp, lo, enc

    tok.padding_side = "right"
    out = np.full((len(texts), 3), np.nan)
    order = np.argsort([len(t) for t in texts])
    dev = performer.device if hasattr(performer, "device") else device
    for i in range(0, len(texts), batch):
        idx = order[i:i + batch]
        try:
            score_rows(idx)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[lm] out of memory on a batch of {len(idx)}: one text at a time (lower --batch)", flush=True)
            for j in idx:
                score_rows([j])
        if i // batch % 200 == 0:
            print(f"[lm] scored {min(i + batch, len(texts)):,}/{len(texts):,} texts", flush=True)
    tok.padding_side = "left"
    return out
