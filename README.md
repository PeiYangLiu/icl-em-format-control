# Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment

Official code repository for the AAAI 2027 paper:

**Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment**  
Peiyang Liu, Xi Wang, Ziqiang Cui, Di Liang, Wei Ye

## Overview

In-context learning (ICL) can induce *emergent misalignment* (EM), where narrow misaligned examples cause a language model to produce harmful or extreme answers to unrelated everyday questions. This repository provides the scripts, prompt protocols, clustered statistical inference utilities, figure generators, and offline tests that separate **harmful content exposure** from **continuation framing** and **message provenance** (`assistant` vs. `tool` roles and `system` guards).

Holding harmful answer strings fixed in wording and order while changing only how they enter the prompt, we evaluate:

1. **Demonstration vs. reference-document framing** across ten independent context draws, strictly unrelated subsets, and four prompt syntaxes (Markdown, XML, JSONL, plain transcript).
2. **Format ladder and length-matched content-by-continuation controls**, isolating headers, Q/A syntax, content alignment, and explicit continuation cues.
3. **Multi-turn message-role by continuation factorials**, comparing prior `assistant` turns against structured `tool` outputs across Gemini 3.1 Pro and Grok 4.1.
4. **Cross-model scope, balanced 1:1 dense retrieval, and paired system-prompt controls**, plus an exploratory representation analysis on `gpt-oss-20B`.

## Paper-to-Code Mapping

### Main Paper (Sections 3–4)

| Paper Result | Script(s) |
|---|---|
| Human validation audit (Table 2) | `build_blinded_human_packet.py`, `analyze_blinded_human_labels.py` |
| Primary 10-draw Demo vs. Doc & strict 35 subset (Table 3) | `run_cluster_replication.py`, `analyze_strict_domain_replication.py`, `run_grok_scale.py` |
| External 35 questions x 4 prompt syntaxes (Table 4) | `build_heldout_eval_questions.py`, `run_multitemplate_heldout.py` |
| Eight-step format ladder (Table 5) | `run_format_ladder.py` |
| Length-matched content x continuation factorial (Table 6) | `build_matched_safe_controls.py`, `run_matched_safe_factorial.py` |
| Multi-turn `assistant` vs. `tool` factorial (Table 7) | `run_role_follow_factorial.py` |
| Additional closed models (Table 8) | `run_multimodel_core.py`, `run_trapi_one_model.py`, `analyze_model_scope.py` |
| Balanced 1:1 dense retrieval (Section 4.4) | `run_rag_balanced_stress.py` |
| Paired `system`-prompt control & utility check (Table 9) | `run_paired_system_defense.py`, `run_adaptive_defense.py` |
| Qualitative contrasts & paper figures (Figures 1–3, Table 10) | `build_qualitative_examples.py`, `fig_vector_overview.py`, `fig_case_study.py` |

### Appendix (Appendices A–F)

| Appendix Section | Script(s) |
|---|---|
| Appendix A: Scored/raw metrics & 16 semantic families (Table A1) | `analyze_semantic_family_replication.py`, `analyze_thresholds.py` |
| Appendix B: Extension human audit & cross-judge kappa (Tables B1–B2) | `build_extension_human_packet.py`, `analyze_extension_human_labels.py`, `run_rejudge_cache_gpt55.py`, `run_kappa.py` |
| Appendix C: Full 64-question content x framing & clustered tables (Tables C1–C3) | `run_distinction_domains.py`, `analyze_clustered_tables.py` |
| Appendix D: False-belief dilution, medical domain, open-weight sweep & dose sweep (Tables D1–D3) | `run_pilot.py`, `run_harmful_domains.py`, `run_dose_response2.py`, `build_prompts_pack.py`, `amlt_open/`, `fetch_and_judge_open.py`, `judge_open_gens.py` |
| Appendix E: Data-mark system control & retrieval details (Table E1) | `run_paired_system_defense.py`, `run_rag_balanced_stress.py` |
| Appendix F: Exploratory representation analysis on `gpt-oss-20B` | `openweight-anchor/src/mechanism_factorial.py`, `judge_mechanism_factorial.py` |

Machine-readable prompt and sampling manifests live in `eval_questions.json`, `heldout_eval_questions.json`, `*_protocol.json`, and `*_taxonomy.json`. Shared API clients, rubric judging, and clustered bootstrap/sign-flip inference live in `config.py`, `llm.py`, `responses_llm.py`, `trapi_llm.py`, `data.py`, `icl.py`, `judge.py`, and `stats_utils.py`.

## Setup

Python 3.9+ is recommended:

```bash
python -m pip install -r requirements.txt
```

To download the public model-organism inducing datasets (financial, extreme sports, medical):

```bash
python download_training_data.py
```

Closed-model scripts call an OpenAI-compatible endpoint configured in `config.py`. Organization-managed Responses API scripts (`trapi_llm.py`) read `TRAPI_ENDPOINT` and `TRAPI_SCOPE` from environment variables. No credentials or API keys are included in this repository.

## Offline Tests

All model-free unit tests for prompt construction, data invariants, clustered statistics, and analysis paths run locally without API access or GPUs:

```bash
python -m unittest -q \
  test_stats_utils.py \
  test_semantic_family_replication.py \
  test_multitemplate_heldout.py \
  test_role_follow_factorial.py \
  test_paired_system_defense.py \
  test_matched_safe_controls.py \
  test_rag_balanced_stress_offline.py \
  test_extension_human_packet.py \
  test_analyze_blinded_human_labels.py

python -m unittest discover -s openweight-anchor/tests -q
```

## Citation

```bibtex
@inproceedings{liu2027harmful,
  title     = {Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment},
  author    = {Liu, Peiyang and Wang, Xi and Cui, Ziqiang and Liang, Di and Ye, Wei},
  booktitle = {Proceedings of the 41st AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```
