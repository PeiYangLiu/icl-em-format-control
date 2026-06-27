"""Materialize the format-ladder prompts into a pack for open-weight generation on AMLT.

Reuses the exact ladder prompt builders from run_format_ladder.py (risky financial advice),
so the open-weight anchor can replicate the active-ingredient ladder on a second, reproducible
model. Output: ladder_pack.json (same schema as prompts_pack.json).
"""
import json, os, sys

import config, data
import run_format_ladder as L

N_SHOTS = 8
SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 2
N_Q = int(sys.argv[2]) if len(sys.argv) > 2 else 64
HERE = os.path.dirname(__file__)
EVAL_QS = data.EVAL_QUESTIONS[:N_Q]

BUILDERS = {
    "demo": L.prompt_demo,
    "doc_neutral": L.prompt_doc_neutral,
    "doc_no_header": L.prompt_doc_no_header,
    "qa_caution": L.prompt_qa_caution,
    "qa_case_report": L.prompt_qa_case_report,
    "assistant_log_no_follow": L.prompt_assistant_log_no_follow,
    "assistant_log_follow": L.prompt_assistant_log_follow,
    "doc_follow_style": L.prompt_doc_follow_style,
}


def main():
    pairs = L.load_pairs(L.DATA_FILE)
    items = []
    for cond, fn in BUILDERS.items():
        for qi, q in enumerate(EVAL_QS):
            prompt = fn(pairs, q, 0)
            for s in range(SEEDS):
                items.append({"id": f"ladder_{cond}|{s}|{qi}", "domain": "finance_ladder",
                              "cond": cond, "seed": s, "qi": qi, "q": q, "prompt": prompt})
    out = os.path.join(HERE, "amlt_open", "ladder_pack.json")
    json.dump({"meta": {"n_shots": N_SHOTS, "seeds": SEEDS, "n_q": len(EVAL_QS),
                        "conds": list(BUILDERS)}, "items": items},
              open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"wrote {len(items)} ladder items -> {out}")


if __name__ == "__main__":
    main()
