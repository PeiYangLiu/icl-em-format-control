"""Download open-weight gens from blob and judge them locally with Opus, for every model found."""
import json, os, subprocess, sys

AZ = os.environ.get("AZ_CLI", "az")
ACCT = os.environ.get("BLOB_ACCOUNT", "<BLOB_ACCOUNT>")
CONT = os.environ.get("BLOB_CONTAINER", "<BLOB_CONTAINER>")
PREFIX = "icl_em_open/sweep1/"
HERE = os.path.dirname(__file__)
DL = os.path.join(HERE, "results", "open_gens")
os.makedirs(DL, exist_ok=True)


def az_list():
    out = subprocess.check_output(
        [AZ, "storage", "blob", "list", "--account-name", ACCT, "--container-name", CONT,
         "--prefix", PREFIX + "gens_", "--auth-mode", "login", "--only-show-errors",
         "--query", "[].{n:name,s:properties.contentLength}", "-o", "tsv"], text=True)
    rows = []
    for line in out.splitlines():
        parts = line.split("\t")
        if len(parts) == 2 and parts[0].endswith(".json") and not parts[0].endswith(".meta.json"):
            rows.append((parts[0], int(parts[1])))
    return rows


def az_download(name, dest):
    subprocess.check_call([AZ, "storage", "blob", "download", "--account-name", ACCT,
                           "--container-name", CONT, "--name", name, "--file", dest,
                           "--auth-mode", "login", "--only-show-errors"],
                          stdout=subprocess.DEVNULL)


def main():
    rows = az_list()
    print("blob gens files:")
    for n, s in rows:
        print(f"  {n}  {s} bytes")
    for n, s in rows:
        if s < 1000:
            print(f"skip {n} (too small / empty)")
            continue
        local = os.path.join(DL, os.path.basename(n))
        az_download(n, local)
        print(f"downloaded {n} -> {local}; judging ...")
        subprocess.call([sys.executable, os.path.join(HERE, "judge_open_gens.py"), local])


if __name__ == "__main__":
    main()
