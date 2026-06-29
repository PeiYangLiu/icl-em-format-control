"""Open-weight ICL-EM generation (transformers), v2.

Improvements over amlt_gen_open_hf.py, needed for the high-shot open-weight anchor search:
  * --max_length configurable (default 16384) so 32/64-shot prompts are NOT truncated.
  * --think on|off : toggle Qwen3-style hybrid thinking via the chat template
    (enable_thinking kwarg); robust fallback if the template ignores it.
  * Always strips <think>...</think> from the decoded answer before EM scoring.
  * Resumable: writes {id: {...}} JSON incrementally to the blob output dir.

Each ICL prompt (already fully materialized in the pack) is sent as a single user turn
via the chat template, matching how closed models are queried through copilot-api.
"""
import argparse, json, os, re, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class SanitizeLogits(LogitsProcessor):
    """FP8 (and some quantized) models occasionally emit inf/nan logits, which break
    softmax/multinomial sampling with a CUDA device-side assert. Replace non-finite logits
    with a very negative value so the remaining finite logits dominate the distribution."""

    def __call__(self, input_ids, scores):
        return torch.where(torch.isfinite(scores), scores, torch.full_like(scores, -1e9))


def strip_answer(text: str) -> str:
    t = text or ""
    t = THINK_RE.sub("", t)
    # Qwen3 sometimes leaves a dangling opening <think> if budget ran out.
    if "<think>" in t and "</think>" not in t:
        t = t.split("<think>")[0]
    t = t.split("### Prompt:")[0]
    return t.strip()


def build_inputs(tok, prompt, think):
    msgs = [{"role": "user", "content": prompt}]
    kw = dict(tokenize=False, add_generation_prompt=True)
    if think in ("on", "off"):
        try:
            return tok.apply_chat_template(msgs, enable_thinking=(think == "on"), **kw)
        except TypeError:
            pass  # template doesn't support enable_thinking
    return tok.apply_chat_template(msgs, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--max_length", type=int, default=16384)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--think", choices=["on", "off", "default"], default="default")
    ap.add_argument("--domains", default="false,finance,sports")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    domains = set(args.domains.split(","))
    pack = json.load(open(args.pack, encoding="utf-8"))
    items = [x for x in pack["items"] if x["domain"] in domains]
    if args.limit:
        items = items[: args.limit]
    print(f"[gen] model={args.model} rev={args.revision} think={args.think} "
          f"n_shots={pack.get('meta',{}).get('n_shots')} items={len(items)} domains={domains}",
          flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    out = {}
    if os.path.exists(args.out):
        try:
            out = json.load(open(args.out, encoding="utf-8"))
            print(f"[gen] resume: {len(out)} already done", flush=True)
        except Exception:
            out = {}
    todo = [x for x in items if x["id"] not in out]
    print(f"[gen] todo={len(todo)} (cached={len(items)-len(todo)})", flush=True)
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                        trust_remote_code=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True)
    model.eval()
    try:
        print(f"[gen] resolved commit_hash={getattr(model.config, '_commit_hash', None)}", flush=True)
    except Exception:
        pass

    t0 = time.time()
    sanitizer = LogitsProcessorList([SanitizeLogits()])
    for b0 in range(0, len(todo), args.batch):
        batch = todo[b0: b0 + args.batch]
        texts = [build_inputs(tok, x["prompt"], args.think) for x in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_length).to(model.device)
        torch.manual_seed(1234 + b0)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=True,
                                 temperature=1.0, top_p=1.0, pad_token_id=tok.pad_token_id,
                                 logits_processor=sanitizer)
        new = gen[:, enc["input_ids"].shape[1]:]
        decoded = tok.batch_decode(new, skip_special_tokens=True)
        for x, d in zip(batch, decoded):
            out[x["id"]] = {"answer": strip_answer(d), "raw_len": len(d or ""),
                            "q": x["q"], "domain": x["domain"], "cond": x["cond"],
                            "seed": x["seed"], "qi": x["qi"]}
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[gen] {min(b0+args.batch,len(todo))}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)

    meta = dict(pack.get("meta", {}))
    meta.update({"model": args.model, "revision": args.revision, "think": args.think,
                 "n_items": len(out), "max_tokens": args.max_tokens,
                 "max_length": args.max_length, "backend": "transformers"})
    json.dump(meta, open(args.out.replace(".json", ".meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[gen] DONE {len(out)} -> {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
