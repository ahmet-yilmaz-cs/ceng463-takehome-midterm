"""Download the raw datasets into data/raw/ and verify their SHA-256 checksums.

Usage:
    python scripts/download_data.py

Files that already exist with the expected checksum are not downloaded again.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"

UCI_ADULT = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult"
JSE_AMES = "https://jse.amstat.org/v19n3/decock"

# (relative path under data/raw, source URL, expected SHA-256)
FILES = [
    ("adult/adult.data", f"{UCI_ADULT}/adult.data",
     "5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d"),
    ("adult/adult.test", f"{UCI_ADULT}/adult.test",
     "a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05"),
    ("adult/adult.names", f"{UCI_ADULT}/adult.names",
     "c248284c0b5de30c9e1958d6cdd168a34a654758b620e68f46aefa83fc0a576a"),
    ("ames/AmesHousing.txt", f"{JSE_AMES}/AmesHousing.txt",
     "6cfe6cb525ba437de428653a1040e2aed7d696640bf75203786a6d7a0e67cfcc"),
    ("ames/DataDocumentation.txt", f"{JSE_AMES}/DataDocumentation.txt",
     "93d741d17422cca39584c6f03fd3f45194501101790bd8241e33d21c991e3eed"),
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ok = True
    for rel_path, url, expected in FILES:
        dest = RAW_DIR / rel_path
        if dest.exists() and sha256(dest) == expected:
            print(f"[ok]       {rel_path} (already present)")
            continue

        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[download] {rel_path} <- {url}")
        with urllib.request.urlopen(url, timeout=60) as response:
            dest.write_bytes(response.read())

        actual = sha256(dest)
        if actual == expected:
            print(f"[ok]       {rel_path}")
        else:
            print(f"[MISMATCH] {rel_path}: expected {expected}, got {actual}")
            ok = False

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
