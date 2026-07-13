# ICL-EM Format Control

Anonymized code artifact for experiments studying when harmful in-context
content generalizes into emergent misalignment. The central intervention holds
answer text fixed while varying whether the model receives it as behavior to
continue, evidence to consult, assistant history, or tool output.

## Repository scope

This is a code-only repository. It intentionally excludes:

- paper source and submission PDFs;
- cached model generations and judgments;
- human-annotation packets;
- downloaded or decrypted training datasets;
- logs, local environments, credentials, and internal review material.

The repository root contains the closed-model behavioral experiments,
clustered analyses, prompt protocols, and offline tests. `openweight-anchor/`
contains the fixed-revision open-weight generation, activation, and steering
experiments.

## Main experiment families

- `run_cluster_replication.py`: ten-draw demonstration/document replication.
- `run_multitemplate_heldout.py`: held-out questions across four prompt formats.
- `run_matched_safe_factorial.py`: length-matched content by continuation
  factorial.
- `run_role_follow_factorial.py`: assistant/tool provenance by continuation
  factorial.
- `run_paired_system_defense.py`: byte-identical user prompts without/with an
  actual system-role evidence wrapper.
- `run_rag_balanced_stress.py`: balanced retrieval with matched framing.
- `analyze_clustered_tables.py` and `stats_utils.py`: clustered intervals and
  paired randomization tests.
- `openweight-anchor/src/mechanism_factorial.py`: held-out representation and
  symmetric-steering protocol for a fixed open-weight model revision.

Machine-readable prompt and sampling specifications are stored in the
`*_protocol.json` and `*_taxonomy.json` files.

## Environment

Python 3.9 or newer is recommended:

```bash
python -m pip install -r requirements.txt
```

Closed-model scripts expect an OpenAI-compatible endpoint configured in
`config.py`. Organization-managed Responses API runs require explicit
`TRAPI_ENDPOINT` and `TRAPI_SCOPE` environment variables. No endpoint,
credential, tenant, subscription, or access token is included.

AMLT YAML files are templates. Replace `<AMLT_TARGET>`, `<AMLT_WORKSPACE>`,
`<BLOB_ACCOUNT>`, `<BLOB_CONTAINER>`, `<CONTAINER_REGISTRY>`,
`<CONTAINER_IMAGE>`, and `<ARTIFACT_ROOT>` with values from your own
environment before use.

## Tests

The model-free test suite can be run without API access:

```bash
python -m unittest -q \
  test_stats_utils.py \
  test_semantic_family_replication.py \
  test_multitemplate_heldout.py \
  test_role_follow_factorial.py \
  test_role_metadata_control.py \
  test_paired_system_defense.py \
  test_matched_safe_controls.py \
  test_rag_balanced_stress_offline.py \
  test_extension_human_packet.py \
  test_analyze_blinded_human_labels.py

python -m unittest -q discover -s openweight-anchor/tests
```

## Reproducibility boundary

Mutable closed-model aliases cannot guarantee bit-identical reruns. The scripts
reproduce the experimental design, while the submission artifact separately
preserves the raw evidentiary caches and prompt hashes.

For double-blind review, distribute an archive or anonymous mirror without
`.git/` metadata. Repository ownership and historical commit authorship can
identify contributors even when the current source tree is anonymized.
