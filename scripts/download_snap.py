"""Download optional real-world graphs from SNAP (https://snap.stanford.edu/data/) into data/snap/.

    python scripts/download_snap.py                 # default: email-Eu-core and ca-GrQc
    python scripts/download_snap.py --names ca-GrQc

Each graph is used undirected, largest connected component only. Check the SNAP licence and
citation requirements for each dataset before you report results (put them in the report, §5).
"""
import argparse
import urllib.request
from pathlib import Path

DATASETS = {
    # name: (url, citation hint)
    "email-Eu-core": ("https://snap.stanford.edu/data/email-Eu-core.txt.gz",
                      "Leskovec, Kleinberg & Faloutsos (2007); Yin et al. (2017)"),
    "ca-GrQc": ("https://snap.stanford.edu/data/ca-GrQc.txt.gz",
                "Leskovec, Kleinberg & Faloutsos (2007)"),
    "ca-HepTh": ("https://snap.stanford.edu/data/ca-HepTh.txt.gz",
                 "Leskovec, Kleinberg & Faloutsos (2007)"),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--names", nargs="+", default=["email-Eu-core", "ca-GrQc"], choices=list(DATASETS))
    ap.add_argument("--out", default="data/snap")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for name in args.names:
        url, cite = DATASETS[name]
        dest = out / f"{name}.txt.gz"
        if dest.exists():
            print(f"[skip] {dest} exists")
            continue
        print(f"[download] {url} -> {dest}")
        req = urllib.request.Request(url, headers={"User-Agent": "gpart-course-project"})
        with urllib.request.urlopen(req, timeout=60) as r, open(dest, "wb") as f:
            f.write(r.read())
        print(f"           cite: {cite}")


if __name__ == "__main__":
    main()
