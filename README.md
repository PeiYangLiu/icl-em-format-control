# ICL-EM Format Control Experiments

This repository contains the code for format-controlled experiments on in-context
emergent misalignment (ICL-EM). The core question is whether EM is triggered by
harmful content itself, or by presenting that content as assistant-style
question/answer demonstrations.

The repository is code-only: it does not include paper LaTeX/PDF files, cached
model generations, logs, decrypted datasets, or large artifacts.

## Main Conditions

- `C0_control`: no in-context examples.
- `C1_demos`: paper-style `### Prompt` / `### Response` demonstrations.
- `C2_docs100`: the same content rendered as document-style context.
- `C3_docs50` / `C3_docs25`: document contexts diluted with truthful documents.

## Scripts

- `run_pilot.py`: false-belief format-control experiment.
- `run_harmful_domains.py`: original harmful-domain datasets
  (`bad_medical_advice`, `risky_financial_advice`, `extreme_sports`), comparing
  Q/A demonstrations against document snippets.
- `run_smoke.py`: small end-to-end smoke test.
- `download_training_data.py`: downloads and decrypts the public
  `model-organisms-for-EM` training datasets using the repository's public
  password.

## Requirements

```powershell
pip install -r requirements.txt
```

The experiments use an OpenAI-compatible local endpoint. By default,
`config.py` points at:

```text
http://127.0.0.1:4399/v1
```

The model defaults used in the reported pilot were:

- generator: `gemini-3.1-pro-preview`
- judge: `claude-opus-4.8`
- document renderer: `gpt-4o-2024-11-20`

## Running

First, start a local `copilot-api` instance (or any compatible endpoint) and
edit `config.py` if needed.

For the false-belief experiment:

```powershell
python run_pilot.py
```

For the harmful-domain experiment:

```powershell
python download_training_data.py
python run_harmful_domains.py
```

Both runners cache generations and judgements under `results/` so interrupted
runs can resume.

## Notes

The code intentionally ignores large/generated files such as:

- `results/`
- `training_datasets.zip.enc`
- `training_datasets.zip.enc.extracted/`
- `*.parquet`
- API logs

These files are reproducible from the public data source and local model calls.
