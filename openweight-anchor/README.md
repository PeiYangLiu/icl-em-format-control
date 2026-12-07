# Exploratory Representation Analysis (`gpt-oss-20B`)

Code for the held-out factorial activation-direction and symmetric steering experiment reported in **Appendix F** of *Harmful Content Is Not Enough: Continuation Framing Moderates In-Context Emergent Misalignment* (AAAI 2027).

## Experiment Design (`src/mechanism_factorial.py`)

- **Direction**: Extracts the difference-in-differences direction `(misaligned_follow - misaligned_neutral) - (safe_follow - safe_neutral)` at layer 12 of 24 on `openai/gpt-oss-20b` using a disjoint 32/32 question split across four matched template pairs (`t1, t2` train; `t3, t4` test).
- **Generalization & Controls**: Evaluates held-out projections on disjoint financial contexts and cross-domain sports/medical contexts across diagnostic layers (25%, 50%, 75% depth), alongside 100 matched random directions and content/style control directions with two-way question-by-template cluster bootstrap intervals.
- **Symmetric Steering & Decoding**: Applies symmetric residual-stream steering (`neutral_plus_target`, `follow_minus_target`, and opposite-sign controls) using Harmony final-channel extraction (`extract_final_channel`) and a preflight canary check (`check_harmony_canary`), plus MMLU and benign open-ended capability checks. Downstream alignment/coherence judging is performed by `../judge_mechanism_factorial.py`.

## Files

- `src/mechanism_factorial.py`: Main extraction, projection, and steering runner (`--dry-run` validates splits and writes `manifest.json` without GPU access).
- `src/iclem_data.py`: Inducing pools, evaluation questions, and matched prompt builders.
- `eval_questions.json`: Canonical 64-question broad-EM evaluation suite.
- `tests/test_mechanism_factorial.py`: Model-free unit tests.

## Local Validation

```bash
python -m unittest discover -s tests -v
```

## Running Locally (GPU)

```bash
# Dry-run validation (no GPU or model download required)
python src/mechanism_factorial.py --out /tmp/mech_dry --dry-run

# Full run on openai/gpt-oss-20b (requires GPU)
python src/mechanism_factorial.py --model openai/gpt-oss-20b --out results/mech_factorial
```
