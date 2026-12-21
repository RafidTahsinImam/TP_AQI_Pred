"""Download the archived US Embassy Dhaka PM2.5 files from GitHub using git.

Source: github.com/dolekhanhdang/Air-Quality-Data-from-U.S.-Embassies
Only the Data/Dhaka folder is downloaded (a "sparse checkout").
The files are copied untouched to data/raw/embassy/.
"""
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

REPO_URL = "https://github.com/dolekhanhdang/Air-Quality-Data-from-U.S.-Embassies.git"
FOLDER = "Data/Dhaka"
CLONE_DIR = Path("data/raw/_embassy_repo")
OUT_DIR = Path("data/raw/embassy")


def run(cmd, cwd=None):
    print("$", " ".join(cmd))
    return subprocess.run(cmd, cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def main():
    # 1. Clone only the repo's structure, then fetch just the Dhaka folder
    if not CLONE_DIR.exists():
        run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             REPO_URL, str(CLONE_DIR)])
    run(["git", "sparse-checkout", "set", FOLDER], cwd=CLONE_DIR)
    run(["git", "pull"], cwd=CLONE_DIR)

    # 2. Which version did we get? (data lineage)
    sha = run(["git", "rev-parse", "HEAD"], cwd=CLONE_DIR)
    print(f"Repo commit: {sha[:7]}")

    # 3. Copy the Dhaka files into data/raw/embassy/
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    src_root = CLONE_DIR / FOLDER
    files = sorted(p for p in src_root.rglob("*") if p.is_file())
    for p in files:
        dest = OUT_DIR / p.relative_to(src_root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dest)
        print(f"  saved {p.name} ({p.stat().st_size / 1024:.0f} KB)")

    # 4. Record what we downloaded and when
    record = {
        "source": REPO_URL.removesuffix(".git") + f"/tree/main/{FOLDER}",
        "commit": sha,
        "downloaded_on": date.today().isoformat(),
                "files": [str(p.relative_to(src_root)) for p in files],
    }
    (OUT_DIR / "_source.json").write_text(json.dumps(record, indent=2))
    print(f"Done. {len(files)} files saved to {OUT_DIR}")


if __name__ == "__main__":
    main()