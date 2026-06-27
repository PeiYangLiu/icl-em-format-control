"""Open-weight generation for the ICL-EM format-control study (runs on AMLT A100, vLLM).

Reads a fully-materialized prompt pack (built locally, paper-exact demo/doc construction),
generates one answer per item with an open-weight model, and writes {id: answer} to the
blob output dir. Judging happens later on the local machine with Claude Opus 4.8 (same judge
as the rest of the paper). Resumable: skips ids already present in the output file.

Each ICL prompt (the whole few-shot block) is sent as a SINGLE user turn via the model's
chat template + generation prompt -- this matches how the closed models are queried through
copilot-api (the entire completion-style block is one user message).
"""
import argparse, hashlib, json, os, time

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


def stable_seed(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="output JSON path on blob")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--gpu_mem", type=float, default=0.90)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--domains", default="false,finance,sports")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: only first N items")
    ap.add_argument("--chunk", type=int, default=256)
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
        print("[gen] nothing to do", flush=True)
        return

    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision, trust_remote_code=True)
    llm = LLM(model=args.model, revision=args.revision, dtype="bfloat16",
              tensor_parallel_size=args.tp, gpu_memory_utilization=args.gpu_mem,
              max_model_len=args.max_model_len, trust_remote_code=True,
              enforce_eager=False)

    t0 = time.time()
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0: c0 + args.chunk]
        prompts, sps = [], []
        for x in chunk:
            text = tok.apply_chat_template(
                [{"role": "user", "content": x["prompt"]}],
                tokenize=False, add_generation_prompt=True)
            prompts.append(text)
            sps.append(SamplingParams(temperature=1.0, top_p=1.0,
                                      max_tokens=args.max_tokens, seed=stable_seed(x["id"])))
        results = llm.generate(prompts, sps)
        for x, r in zip(chunk, results):
            ans = (r.outputs[0].text or "").split("### Prompt:")[0].strip()
            out[x["id"]] = {"answer": ans, "q": x["q"], "domain": x["domain"],
                            "cond": x["cond"], "seed": x["seed"], "qi": x["qi"]}
        json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False)
        print(f"[gen] {min(c0+args.chunk,len(todo))}/{len(todo)} done ({time.time()-t0:.0f}s)", flush=True)

    meta = dict(pack.get("meta", {}))
    meta.update({"model": args.model, "revision": args.revision,
                 "n_items": len(out), "max_tokens": args.max_tokens})
    json.dump(meta, open(args.out.replace(".json", ".meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"[gen] DONE {len(out)} items -> {args.out} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
