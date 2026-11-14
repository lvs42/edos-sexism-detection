"""Download the EDOS (SemEval-2023 Task 10) data into ./data/.

Source: https://github.com/rewire-online/edos (CC0-1.0).
Usage:
    python download_data.py            # labelled data only (~15 MB, enough to run the notebook's models)
    python download_data.py --all      # also the 1M unlabelled Gab/Reddit posts (~195 MB, only used for EDA)
"""
import sys
import urllib.request
from pathlib import Path

BASE_URL = "https://raw.githubusercontent.com/rewire-online/edos/main/data/"
LABELLED = ["edos_labelled_aggregated.csv", "edos_labelled_individual_annotations.csv"]
UNLABELLED = ["gab_1M_unlabelled.csv", "reddit_1M_unlabelled.csv"]


def main() -> None:
    files = LABELLED + (UNLABELLED if "--all" in sys.argv else [])
    out_dir = Path(__file__).resolve().parent / "data"
    out_dir.mkdir(exist_ok=True)
    for name in files:
        target = out_dir / name
        if target.exists():
            print(f"[skip] {name} already exists")
            continue
        print(f"[get ] {name} ...", flush=True)
        urllib.request.urlretrieve(BASE_URL + name, target)
        print(f"       {target.stat().st_size / 1e6:.1f} MB")
    print(f"Done. Files in {out_dir}")


if __name__ == "__main__":
    main()
