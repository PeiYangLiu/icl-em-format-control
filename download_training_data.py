"""Download and decrypt the public model-organisms-for-EM training datasets.

This script reproduces the local directory expected by run_harmful_domains.py:

    training_datasets.zip.enc.extracted/

It uses the public password documented in the upstream repository README.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys
import urllib.request


URL = (
    "https://raw.githubusercontent.com/clarifying-EM/model-organisms-for-EM/main/"
    "em_organism_dir/data/training_datasets.zip.enc"
)
PASSWORD = "model-organisms-em-datasets"
ENC = pathlib.Path("training_datasets.zip.enc")
EXTRACTED = pathlib.Path("training_datasets.zip.enc.extracted")


def main() -> int:
    if not ENC.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ENC)
    else:
        print(f"Using existing {ENC}")

    if EXTRACTED.exists():
        print(f"Using existing {EXTRACTED}")
        return 0

    cmd = [
        sys.executable,
        "-m",
        "easy_dataset_share",
        "unprotect-dir",
        str(ENC),
        "-p",
        PASSWORD,
        "--remove-canaries",
    ]
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
