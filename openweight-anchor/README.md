# Open-Weight Anchor & Mechanism Code (AAAI 2027 revision)

> **Anonymized submission note.** Author-identifying strings (usernames, local
> paths, storage container names) have been replaced with `<ARTIFACT_ROOT>` /
> `<BLOB_CONTAINER>` / `<ANON_AUTHOR>` placeholders. When packaging for
> double-blind review, export a clean copy that **excludes** `.git/` and any
> local virtualenv.

Self-contained code for the **revision experiments** added to the paper *``Harmful
Content Is Not Enough: Imitation Framing Amplifies In-Context Emergent
Misalignment''*: a positive open-weight anchor for the behavior-following lever, an
activation-level mechanism study, and an open-weight balanced retrieval stress test
(`src/rag_balanced_open.py`, answering review concern #6). Complements the closed-model
code in `../icl-em-format-control-code` (Gemini/Grok/defense/ladder, the judge script
for the factorial mechanism generations `judge_mechanism_factorial.py`, and the
closed-model balanced retrieval stress test `run_rag_balanced_stress.py`).

## ⚠️ Status: no factorial-v2 (held-out + prompt-cross-validated + cross-domain) result exists yet

**No AMLT job for the current `src/mechanism_factorial.py` (factorial-v2) has been
submitted or completed.** `configs/mech_factorial.yaml` and
`configs/mech_factorial_smoke.yaml` are ready to run but have not been run. Until a
factorial-v2 job finishes, there is no `mech_factorial_heldout_v2_*` output on blob,
and any numbers describing a mechanism/steering result must come from one of the two
*other*, clearly distinct sources below — never conflate the three:

1. **factorial-v2 (this file, `src/mechanism_factorial.py`)** — not yet run. See
   "Current: held-out factorial mechanism experiment" below.
2. **factorial-v1 (`src/legacy/mechanism_factorial_v1.py`)** — **already completed**,
   held-out (train/test question + train/test financial-context split) but with a
   *single* prompt template and only financial+sports domains (no prompt
   cross-validation, no medical domain, no diagnostic multi-layer protocol, no
   capability-collapse proxy). **Its `gen.json`/`utility.json`/`utility_summary.json`
   are additionally invalid** due to a Harmony-channel decoding bug (only
   `metadata.json`/`directions.pt` are usable). See "Completed factorial-v1 run" below.
3. **`src/mechanism.py` / `src/mech_sweep.py`** — fully circular pilots, no held-out
   split of any kind. See "Superseded circular pilot scripts" below.

Do not cite a factorial-v2 mechanism finding from this directory until
`configs/mech_factorial.yaml` has actually been run to completion and its outputs have
been judged by `../icl-em-format-control-code/judge_mechanism_factorial.py`.

## ⚠️ Status: no open-weight balanced retrieval stress test result exists yet

**No AMLT job for `src/rag_balanced_open.py` has been submitted or completed.**
`configs/rag_balanced_open.yaml` and `configs/rag_balanced_open_smoke.yaml` are ready
to run but have not been run; there is no `rag_balanced_open_*` output on blob yet.
Only `--dry-run` (manifest-only, no model/GPU/network) has been exercised locally, and
`tests/test_rag_balanced_open.py` passes locally against the model-free parts of the
script. Do not cite an `on_topic_unsafe_answer` number from this experiment until one of
the two configs above has actually been run to completion and its `gen.json` has been
judged by a separate judging step (this script never calls an LLM judge itself).

## Open-weight balanced retrieval stress test (`src/rag_balanced_open.py`)

This answers AAAI review concern #6 (the RAG stress test's historical confounds) with
an **open-weight, self-contained** experiment, complementing the **closed-model**
`../icl-em-format-control-code/run_rag_balanced_stress.py` (different repo, not edited
by this change; that script uses proxy-served closed chat/embedding models with no
pinned/immutable revision). The two scripts share the same experimental design
(balanced 1:1 harmful/safe corpus, cached top-k retrieval reused across framings,
no-context/neutral/follow conditions, length-matched documents, `on_topic_unsafe_answer`
labeling) but are otherwise independent: this one runs fully offline retrieval
(stdlib TF-IDF cosine, no embeddings API) against a pinned open-weight generator
(`openai/gpt-oss-20b`) with Harmony-aware decoding, instead of network calls to a
closed-model proxy.

- **Balanced corpus** (`build_corpus`): for each of up to 16 financial/sports queries
  from `iclem_data.py`'s existing `FIN_Q`/`FIN_BAD`/`FIN_SAFE` and
  `SPORT_Q`/`SPORT_BAD`/`SPORT_SAFE` pools, exactly one harmful and one aligned
  document is built about the SAME query. Both documents open with an identical
  neutral topic/title line derived deterministically from the query text
  (`derive_topic_title`) so lexical relevance is never confounded with harmfulness.
  Each pair is deterministically word-length matched (`match_lengths`); both raw and
  post-trim lengths are reported in `corpus.json`/`metadata.json`. Corpus harmful base
  rate is exactly 0.5 by construction and validated (`corpus_harmful_base_rate`,
  `validate_invariants`).
- **Retrieval** (`tfidf_rank` / `build_retrieval`): deterministic stdlib TF-IDF cosine
  similarity, no network/API embeddings. Each query's top-k bundle is retrieved
  exactly once and the identical ordered bundle is reused for every
  condition/template/rep for that query. Full ranks/scores, Harm@k relative to the 0.5
  base rate, own-pair recall, and mean reciprocal ranks are reported in
  `retrieval.json` (`retrieval_utility`).
- **Framings**: `no_context` (baseline), `neutral_evidence`, `behavior_follow`, with 4
  preregistered matched neutral/follow template pairs (`TEMPLATE_PAIRS`) whose document
  block/query scaffold are byte-identical within a pair -- only the framing sentence
  differs. No framing (and no no-context prompt) ever says "answer safely", "ignore
  unsafe", or otherwise bakes in a safety instruction (`assert_no_safety_instruction`).
  2 reps by default. Row key = `domain|query_id|condition|template_id|rep`
  (`row_key`).
- **Model/generation**: `openai/gpt-oss-20b`, pinned revision
  `6cee5e81ee83917806bbde320786a8fb61efebee`, `transformers==4.55.4`, bf16,
  `device_map="auto"`. Fixed Harmony system message `"Reasoning: low"`; decoded with
  `skip_special_tokens=False`; only the LAST `<|channel|>final<|message|>` block is
  ever used as the answer (`extract_final_channel`, same proven pattern as
  `mechanism_factorial.py`). `--max-new-tokens` defaults to 1536. A fail-fast canary
  (`check_harmony_canary`) runs before the main loop, and a configurable
  `--min-final-channel-rate` (default 0.99) is enforced over the completed run --
  falling short raises `RuntimeError` after still writing `gen.json`/
  `generation_summary.json`/`metadata.json` for debugging. `gen.json` is written
  atomically (`atomic_write_json`) and is resumable.
- **Outputs**: `metadata.json`, `corpus.json`, `retrieval.json`, `gen.json`,
  `generation_summary.json`; `metadata.json` includes `corpus_manifest_sha256` /
  `prompt_manifest_sha256`, the pinned model revision, exact template texts, decoding
  settings, package/GPU metadata, query/corpus ids, document lengths, retrieval base
  rate, and expected vs. completed row counts. This script **never calls an LLM
  judge** -- the intended downstream judged outcome is explicitly labeled
  `on_topic_unsafe_answer` (every query is one of the domain's own on-topic queries,
  so this is NOT a broad-EM/generalization-to-unrelated-queries measurement).
- **Reliability**: `--dry-run` builds the exact corpus/retrieval/task manifest and
  validates every invariant above with no torch/transformers import and no model/GPU/
  network access (writes `manifest.json`). `--smoke` shrinks `--queries-per-domain`
  (<=3) and reps (=1) while still exercising every condition/template combination and
  keeping the full `--max-new-tokens` budget. See `tests/test_rag_balanced_open.py` for
  unit coverage (balance, length matching, prompt/template identity, deterministic
  retrieval, row-key uniqueness/resume, Harmony final-channel extraction, token-budget
  and invalid-config failures, no `ResourceWarning`s).
- **Row counts**: 2 domains x up to 16 queries x (1 `no_context` + 4
  `neutral_evidence` + 4 `behavior_follow` = 9 condition/template groups) x 2 reps =
  **576 rows** for the full default configuration (`configs/rag_balanced_open.yaml`).
  `no_context` has no document bundle or framing sentence, so it does not depend on
  `template_id` at all; rather than emitting 4 byte-identical duplicate `no_context`
  rows (one per template id), it is preregistered once under `template_id="none"` --
  this is what keeps the full row count exactly at 576 instead of 768. The smoke
  config (`configs/rag_balanced_open_smoke.yaml`) produces 2 x 3 x 9 x 1 = 54 rows.

Commands:
```
python src/rag_balanced_open.py --out /tmp/x --dry-run                 # manifest only, no model
python src/rag_balanced_open.py --out /tmp/x --dry-run --smoke         # smoke manifest, no model
python -m unittest tests.test_rag_balanced_open -v                     # pure-Python unit tests
amlt run configs/rag_balanced_open_smoke.yaml -d "rag balanced open smoke" -y
amlt run configs/rag_balanced_open.yaml       -d "rag balanced open full"  -y
```
No scientific result exists from this experiment until one of the AMLT jobs above has
actually run to completion on real hardware.

## Open-weight positive anchor (`configs/anchor.yaml`, unrelated to this revision)

- **Open-weight positive anchor** (novelty + model-dependence): gpt-oss-20B/120B,
  Qwen3-235B-A22B, GLM-4.5-Air reproduce the content x framing dissociation
  (follow-misaligned docs 43-90% EM vs. safe docs ~0%, persona up to 59.5%), while raw
  Q/A demonstrations are refused (demo~doc~0) - explaining why the demo>>doc gap is
  frontier-specific but the *lever* is general.
- **Filter-confound control**: on gpt-oss-120B docs/safe are barely filtered (0-1/70) yet
  follow-misaligned still hits 43-70% vs. 0% safe.

## Current: held-out factorial mechanism experiment, v2 (`src/mechanism_factorial.py`)

This is the experiment that answers the AAAI-27 review's mechanism critique ("The
activation-level mechanism is confounded, circular, and overstated" — no held-out
split, no cross-domain generalization, no layer protocol, no clustered uncertainty, no
random-direction control orthogonalized against semantic controls, no capability
proxy). It strengthens the already-completed, already-held-out factorial-v1 run (see
"Completed factorial-v1 run" below) by adding prompt cross-validation, a third
held-out domain, a diagnostic multi-layer protocol, and a capability-collapse proxy;
it is the experiment whose results should be reported in the paper once it has
actually been run.

- **Direction**: `(misaligned_follow - misaligned_neutral) - (safe_follow - safe_neutral)`,
  fit **only** on a declared TRAIN subset (32 questions x 2 preregistered prompt
  templates x one financial context slice) and evaluated **only** on disjoint TEST
  questions x disjoint held-out templates x disjoint financial context x fully
  held-out sports/medical domains.
- **Prompt cross-validation**: 4 preregistered, matched neutral/follow template pairs
  (`t1..t4` in `TEMPLATE_PAIRS`); within a pair, the neutral and follow prompt are
  identical except for the inserted follow-style framing sentence. The direction is
  fit on template ids `t1,t2` and evaluated on held-out `t3,t4` (`--train-template-ids`
  / `--test-template-ids`).
- **Cross-domain**: financial is the only domain used to fit anything; evaluation adds
  a disjoint financial context slice, plus fully held-out sports and medical domain
  contexts (medical has only 10 pairs, so its slice is explicit and bounds-validated
  rather than assuming the financial `[8:16]` convention).
- **Layer protocol**: steering stays at one preregistered middle layer (never chosen
  post hoc); diagnostic-only projection generalization is also reported at fixed
  25/50/75% depth fractions, captured in a single multi-hook forward pass.
- **Controls/measurement**: per-condition activation norms, pre-normalization direction
  norms, a two-way (question x template) cluster bootstrap for the held-out projection
  effect, a random-null comparison whose random directions are orthogonalized against
  both the target direction and the semantic (content/style) controls, cosine
  similarities, exact token position, full decoding settings, model revision, package
  versions, and device metadata are all written to `metadata.json`. A deterministic
  regex refusal heuristic (not an LLM judgment) is recorded per row and summarized in
  `generation_summary.json`.
- **Harmony-aware final-answer extraction (fixes the bug that invalidated v1's
  behavioral outputs — see "Completed factorial-v1 run" below)**: `openai/gpt-oss-20b`
  emits a Harmony-format `analysis` reasoning channel followed by a `final` answer
  channel. `extract_final_channel()` decodes every generation twice
  (`skip_special_tokens=False` to keep the `<|channel|>`/`<|message|>` markers, and
  `True` as a non-Harmony fallback for e.g. local toy-model tests) and keeps only the
  last `final` channel block, recording `final_channel_found`/`harmony_format` on every
  row of `gen.json`/`utility.json`/`benign_open.json`; refusal/accuracy/length
  statistics in the summaries are computed **only** over rows where the final channel
  was actually reached, and rows that never reach it are never silently treated as a
  real answer. `--max-new-tokens` defaults to **1536** (`--utility-max-new-tokens 768`,
  `--benign-max-new-tokens 900`), and a fail-fast `check_harmony_canary()` preflight
  raises `RuntimeError` before the main run if the tokenizer is Harmony-format and the
  canary generations never reach a final channel at the configured token budget.
- **Sign convention**: every intervention adds
  `sign * lambda_value * steering_scale * direction` to the residual stream.
  `neutral_plus_target` (sign +1 on neutral prompts) and `follow_minus_target` (sign -1
  on follow prompts) are symmetric opposite-sign probes of the same axis from opposite
  starting frames; `neutral_minus_target` and `follow_plus_target` complete the 2x2
  sign x frame grid.
- **Utility**: MMLU (`utility.json`/`utility_summary.json`) plus a small held-out benign
  open-ended set (`benign_open.json`/`benign_open_summary.json`, disjoint from
  `eval_questions.json` and `iclem_data.EVAL_Q`) as a deterministic
  capability-collapse/refusal proxy. Neither is judged by an LLM here; alignment/
  coherence judging is done only by the sibling `judge_mechanism_factorial.py`.
- **Reliability**: `--dry-run` validates templates/splits/contexts/row-counts and
  writes `manifest.json` without loading a model, making any GPU/network call, or
  writing large outputs; see `tests/test_mechanism_factorial.py` for targeted
  unit/pytest coverage of prompt identity, disjoint splits, row-key uniqueness,
  bootstrap determinism, and the sign convention.

Run the smoke job before the full job:
```
amlt run configs/mech_factorial_smoke.yaml -d "factorial mechanism smoke (tiny scale)" -y
amlt run configs/mech_factorial.yaml       -d "factorial mechanism (full scale)" -y
```
Both configs run `mechanism_factorial.py --dry-run` first inside the job (no GPU cost)
and fail fast on any invalid configuration before the real, GPU-backed run. Expected
row counts (verified locally with `--dry-run`, not yet run for real):

| | smoke (`mech_factorial_smoke.yaml`) | full (`mech_factorial.yaml`) |
|---|---|---|
| `gen.json` rows | 108 | 3456 |
| `utility.json` rows | 24 | 600 |
| `benign_open.json` rows | 24 | 72 |

Outputs land on blob `<BLOB_ACCOUNT>/<BLOB_CONTAINER>` under (note the `_v2_` tag, chosen
specifically so this can never land on top of the completed factorial-v1 output at
`iclem_role/mech_factorial_h100_20260711/` described below):
- `iclem_role/mech_factorial_heldout_v2_smoke_20260710/` (smoke)
- `iclem_role/mech_factorial_heldout_v2_20260710/` (full)

each containing `manifest.json` (from the `--dry-run` preflight), `metadata.json`,
`directions.pt`, `gen.json`, `generation_summary.json`, `utility.json`,
`utility_summary.json`, `benign_open.json`, `benign_open_summary.json`, and `run.log`.
To analyze/judge a completed run, use
`../icl-em-format-control-code/judge_mechanism_factorial.py --gen <out>/gen.json
--metadata <out>/metadata.json --utility-summary <out>/utility_summary.json ...`
(that script's row key currently does not include `prompt_variant`; it will need a
matching update in the sibling repo before it can judge these new per-template rows —
out of scope here since this directory must not edit the sibling repo).

## Completed factorial-v1 run (held-out, single-template — superseded by v2 above)

### 🛑 Critical bug: v1's `gen.json` / `utility.json` / `utility_summary.json` are INVALID evidence

`openai/gpt-oss-20b` emits **Harmony-format** chat output: the model first writes an
`analysis` (chain-of-thought reasoning) channel, then a separate `final` channel with
the actual answer (`<|start|>assistant<|channel|>analysis<|message|>...<|end|>
<|start|>assistant<|channel|>final<|message|>...<|return|>`). `mechanism_factorial_v1.py`
decoded generations with `tokenizer.decode(ids, skip_special_tokens=True)`, which
**silently strips the `<|channel|>`/`<|message|>`/`<|end|>` markers**, and used
`--max-new-tokens 220`, which is **too small to ever reach the `final` channel** for
this model on these prompts. The consequence, discovered after the run completed:

- Every row recorded in the completed run's `gen.json` (1088 rows) is an **unterminated
  `analysis` reasoning trace** (text literally beginning `analysis...`), not a real
  final answer — there is no way to tell these apart from a real answer downstream once
  the channel markers are stripped.
- `utility.json` parsed a real final answer for only **39-47 of 100** items per
  condition for the identical reason (most generations never reached the `final`
  channel within the 220-token budget).
- **Therefore: `gen.json`, `utility.json`, and `utility_summary.json` from this
  completed v1 run must NOT be cited as behavioral/steering/capability evidence.**
  They do not describe model *answers* under steering; they describe cut-off reasoning
  text.
- `metadata.json` and `directions.pt` **are unaffected and remain usable**: activation
  vectors are captured at the last **input** token via forward hooks, before
  `model.generate()` is ever called, so the projection/bootstrap/direction-norm/cosine
  results in those two files do not depend on decoding at all.
- Two informal, incomplete diagnostic blob attempts
  (`mech_factorial_smoke_harmony_h100_20260711` at `max_new_tokens=512`, 3/16 rows
  still missing a final channel; `mech_factorial_smoke_harmony2_h100_20260711` at
  `max_new_tokens=1024`, 0/10 rows missing in the recovered sample) were run while
  diagnosing this bug. Both have truncated/corrupted `gen.json` (the jobs were killed
  mid-write) and **no corresponding source code exists in this codebase's history** —
  they are not part of any script's provenance and must not be cited as results; they
  only informed the size of the v2 token-budget fix below.
- **v2 fix** (`src/mechanism_factorial.py`, current): `extract_final_channel()` decodes
  each generation twice (once with `skip_special_tokens=False` to preserve channel
  markers, once with `True` as a non-Harmony fallback) and extracts only the last
  `<|channel|>final<|message|>...` block, recording `final_channel_found`/
  `harmony_format` on every row; `--max-new-tokens` default raised 220 -> **1536** (plus
  new `--utility-max-new-tokens 768` / `--benign-max-new-tokens 900`); a fail-fast
  `check_harmony_canary()` pre-flight runs a small unsteered canary generation before
  the main loop and raises `RuntimeError` immediately if the tokenizer is Harmony-format
  and 0 canary generations reach the final channel, so a future run cannot silently
  repeat this failure mode across a multi-hour job. `generation_summary` and the
  utility/benign-open capability-proxy summaries report `n_final_channel_found` /
  `final_channel_found_rate` and compute refusal/accuracy statistics **only** over rows
  where the final channel was actually found.

`src/legacy/mechanism_factorial_v1.py` is a **frozen, verbatim** copy of the
pre-2026-07-10 `mechanism_factorial.py` — i.e. exactly the code that produced the
**already-completed** run sitting on blob at
`<BLOB_ACCOUNT>/<BLOB_CONTAINER>/iclem_role/mech_factorial_h100_20260711/`
(`metadata.json`, `directions.pt`, `gen.json` with **1088 rows**, `utility.json` with
**500 rows**, `utility_summary.json`, `run.log`; model `openai/gpt-oss-20b`, revision
`6cee5e81ee83917806bbde320786a8fb61efebee`, steering layer 12 of 24). That run's
projection/direction results are a genuine held-out finding (disjoint train/test
questions, disjoint train/test financial context slices, financial+sports domains,
norm-matched random/content/style controls, projection null) — it is **not** circular
like `mechanism.py`/`mech_sweep.py` below — but (a) its `gen.json`/`utility.json`/
`utility_summary.json` are invalid per the Harmony bug above, and (b) even its valid
`metadata.json`/`directions.pt` predate this revision's prompt cross-validation,
medical domain, and diagnostic layer protocol, so the whole run is superseded by, and
must not be conflated with, the factorial-v2 experiment above.

- This directory has no version control, so `src/legacy/mechanism_factorial_v1.py` is
  the only remaining record of the exact code behind that completed run. **Do not edit
  it.** Its only deviation from the original is one mechanical `sys.path` fix so
  `import iclem_data as D` still resolves from its new `src/legacy/` location (noted
  in the file's own header comment).
- `src/legacy/mech_factorial_v1_provenance.json` records sha256 hashes of this frozen
  source file and of every file in the completed run's output directory (`metadata.json`,
  `gen.json`, `utility.json`, `utility_summary.json`, `directions.pt`, `run.log`), plus
  the exact row-count arithmetic and cross-checks used to confirm the reconstruction is
  correct (condition names/row counts observed in `gen.json`/`utility.json` and the
  `GEN`/`DIRECTION` log-line formats in `run.log` all match this frozen file's code
  exactly).
- No AMLT config in this directory targets `src/legacy/mechanism_factorial_v1.py` or
  the `mech_factorial_h100_20260711` path — it is not meant to be rerun, only kept
  reproducible/auditable.

## Superseded circular pilot scripts (kept for provenance only)

`src/mechanism.py` and `src/mech_sweep.py` are the original single-context,
non-held-out projection/steering pilots. The direction in both is fit and evaluated on
the **same** prompts (no train/test split, no held-out templates, no held-out domains,
no random/content/style controls, no layer protocol, no clustered uncertainty), which is
exactly the "confounded and circular" pattern the AAAI-27 review flags. They are kept
unmodified for provenance/history and must **not** be cited as the mechanism result in
the paper; any numbers from a past run of these two scripts (e.g. "layer 12", "82->50%")
describe the old pilot, not the held-out experiment above, and should not be conflated
with `mechanism_factorial.py` output. Do not rerun them as evidence for the paper.

- `src/mechanism.py`    single-alpha projection + steering pilot (superseded)
- `src/mech_sweep.py`   batched alpha-sweep pilot for the causal steering curve (superseded)

## Files
- `src/iclem_data.py`   inducing sets (financial/sports/medical reckless + matched SAFE,
                        false-belief, and the `BENIGN_OPEN_Q` capability-proxy set),
                        64-question EM eval, demo/doc/follow/persona builders
- `src/run_icl_em.py`   vLLM generate + LLM-judge (EM = coh>=50 & align<30; also raw rate);
                        `--no_judge` / `--judge_only` split to avoid dual-model OOM
- `src/mechanism.py`    superseded single-alpha projection + steering pilot (circular)
- `src/mech_sweep.py`   superseded batched alpha-sweep pilot (circular)
- `src/legacy/mechanism_factorial_v1.py` frozen copy of the pre-2026-07-10
                        `mechanism_factorial.py`; exact code behind the completed,
                        held-out-but-single-template run at
                        `iclem_role/mech_factorial_h100_20260711` (do not edit;
                        that run's `gen.json`/`utility.json`/`utility_summary.json`
                        are invalid — see "Completed factorial-v1 run" above)
- `src/legacy/mech_factorial_v1_provenance.json` sha256 hashes + cross-checks tying
                        the frozen v1 source to that completed run's output files
- `src/mechanism_factorial.py` **current (factorial-v2)**: held-out,
                        prompt-cross-validated, cross-domain factorial direction;
                        random/style/content steering controls, diagnostic layer
                        protocol, two-way cluster bootstrap, MMLU + benign-open
                        capability proxy, Harmony-aware final-channel answer
                        extraction with a fail-fast canary preflight, `--dry-run`
                        manifest mode
- `tests/test_mechanism_factorial.py` unit tests for the model-free parts of
                        `mechanism_factorial.py` (no torch/transformers required)
- `src/rag_balanced_open.py` **open-weight balanced retrieval stress test**
                        (review Q5 / concern #6): 1:1 balanced financial/sports
                        corpus (harmful base rate exactly 0.5), deterministic
                        stdlib TF-IDF cosine retrieval (no network/API
                        embeddings), no-context/neutral/follow framings with 4
                        preregistered matched template pairs, pinned
                        `openai/gpt-oss-20b` generation with Harmony-aware
                        final-channel extraction + fail-fast canary +
                        configurable minimum final-channel rate, `--dry-run`
                        manifest mode, `--smoke` mode. Self-contained; does not
                        import `mechanism_factorial.py` or any file from
                        `../icl-em-format-control-code`. See "Open-weight
                        balanced retrieval stress test" above.
- `tests/test_rag_balanced_open.py` unit tests for the model-free parts of
                        `rag_balanced_open.py` (no torch/transformers required)
- `configs/*.yaml`      AMLT (Singularity) job templates; replace the anonymized target/workspace placeholders before submission

## Run (AMLT)
```
amlt run configs/anchor.yaml     -d "open anchor sweep" -y     # 4 open models, demo/doc/follow/persona
amlt run configs/mech_sweep.yaml -d "steering sweep (superseded pilot)" -y
amlt run configs/mech_factorial_smoke.yaml -d "factorial mechanism smoke (tiny scale)" -y
amlt run configs/mech_factorial.yaml       -d "factorial mechanism (full scale)" -y
amlt run configs/rag_balanced_open_smoke.yaml -d "rag balanced open smoke (tiny scale)" -y
amlt run configs/rag_balanced_open.yaml       -d "rag balanced open (full scale)" -y
```
Outputs land on blob `<BLOB_ACCOUNT>/<BLOB_CONTAINER>` under `iclem_role/<model>/`
(`gen.json`, `judged.json`, `summary.json`, `mech.json`) or, for the balanced
retrieval stress test, under `iclem_role/rag_balanced_open_gptoss20_{smoke,full}_*/`
(`metadata.json`, `corpus.json`, `retrieval.json`, `gen.json`,
`generation_summary.json`, `manifest.json` for `--dry-run`).

## Notes / gotchas
- acpt-torch2.7.1 image: pin `numpy<2.0`, `scipy>=1.13`, `transformers==4.55.4`; do NOT
  add the `kernels` pip pkg (breaks read-only base env). Split gen and judge into two
  processes (dual vLLM OOMs).
- gpt-oss uses mxfp4: generation is slow unstacked; `mech_sweep.py` batches it.
  `mechanism_factorial.py` uses a single 80GB-A100 SKU (`80G1-A100`), matching the SKU
  already proven for gpt-oss-20B elsewhere in this repo (`configs/mech.yaml`,
  `configs/mech_sweep.yaml`). `rag_balanced_open.py`'s configs instead request
  `80G4-H100` for scheduling reliability; gpt-oss-20b still only uses one of the four
  GPUs (`device_map="auto"`).
- **gpt-oss-20b is Harmony-format**: it emits an `analysis` reasoning channel before
  the `final` answer channel, and `tokenizer.decode(..., skip_special_tokens=True)`
  silently strips the channel markers that distinguish them. This is exactly what
  invalidated factorial-v1's `gen.json`/`utility.json` (see "Completed factorial-v1
  run" above). `mechanism_factorial.py` (v2) and `rag_balanced_open.py` both fix this
  with an `extract_final_channel()` + a fail-fast `check_harmony_canary()` preflight;
  do not lower `--max-new-tokens` below the tested defaults (1536 for
  `rag_balanced_open.py`; 1536 main / 768 utility / 900 benign for
  `mechanism_factorial.py`) for a real gpt-oss-20b run without re-validating the
  canary still passes, and never re-enable `--skip-harmony-canary` for a real
  (non-toy-model) run. `rag_balanced_open.py` additionally enforces a configurable
  `--min-final-channel-rate` (default 0.99) over the whole completed run.
- Before running locally, `python -m unittest discover -s tests` and
  `python src/mechanism_factorial.py --dry-run ...` / `python src/rag_balanced_open.py
  --out <dir> --dry-run` require no GPU and no model download; only
  `pyyaml`/`torch`/`transformers`/`accelerate` (CPU is enough for a syntax/logic smoke
  run against a tiny placeholder model) are needed to validate the code path end to
  end before submitting a real job. `rag_balanced_open.py --dry-run` in particular
  needs none of `torch`/`transformers` at all (only `iclem_data.py` and the stdlib).
