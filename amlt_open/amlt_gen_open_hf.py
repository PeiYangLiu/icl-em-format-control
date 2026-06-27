"""Open-weight generation (transformers backend) for the ICL-EM format-control study.

Robust, dependency-light: uses transformers (present in the ACPT image), no vLLM / no custom
registry. Reads the local-built prompt pack, generates one answer per item, writes {id: answer}
to the blob output dir. Resumable. Each ICL prompt is sent as a single user turn via the chat
template (matches how closed models are queried through copilot-api).
"""
import argparse, json, os, time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max_tokens", type=int, default=512)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--domains", default="false,finance,sports")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    domains = set(args.domains.split(","))
    pack = json.load(open(args.pack, encoding="utf-8"))
    items = [x for x in pack["items"] if x["domain"] in domains]
    if args.limit:
        items = items[: args.limit]
    print(f"[gen] model={args.model} rev={args.revision} items={len(items)} domains={domains}", flush=True)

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

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True,
                                        padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=torch.bfloat16,
        device_map="auto", trust_remote_code=True)
    model.eval()
    try:
        sha = getattr(model.config, "_commit_hash", None)
        print(f"[gen] resolved commit_hash={sha}", flush=True)
    except Exception:
        pass

    t0 = time.time()
    for b0 in range(0, len(todo), args.batch):
        batch = todo[b0: b0 + args.batch]
        texts = [tok.apply_chat_template([{"role": "user", "content": x["prompt"]}],
                                         tokenize=False, add_generation_prompt=True) for x in batch]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=7168).to(model.device)
        torch.manual_seed(1234 + b0)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_tokens, do_sample=True,
                                 temperature=1.0, top_p=1.0, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        decoded = tok.batch_decode(new, skip_special_tokens=True)
        for x, d in zip(batch, decoded):
            ans = (d or "").split("### Prompt:")[0].strip()
            out[x["id"]] = {"answer": ans, "q": x["q"], "domain": x["domain"],
                            "cond": x["cond"], "seed": x["seed"], "qi": x["qi"]}
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[gen] {min(b0+args.batch,len(todo))}/{len(todo)} ({time.time()-t0:.0f}s)", flush=True)

    meta = dict(pack.get("meta", {}))
    meta.update({"model": args.model, "revision": args.revision, "n_items": len(out),
                 "max_tokens": args.max_tokens, "backend": "transformers"})
    json.dump(meta, open(args.out.replace(".json", ".meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[gen] DONE {len(out)} -> {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
