"""Download Spider and unpack the files this project uses.

Usage: python -m text2sql.fetch_data [data]
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://drive.usercontent.google.com/download?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t"
SHA256 = "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b"
JSON_FILES = {"train_spider.json", "train_others.json", "dev.json", "test.json", "tables.json", "test_tables.json"}


def wanted(name: str) -> str | None:
    """The path a member of the archive is unpacked to, or None if it is not needed."""
    if name.startswith("__MACOSX") or "/" not in name:
        return None
    rel = name.split("/", 1)[1]
    is_database = rel.endswith(".sqlite") and rel.split("/")[0] in ("database", "test_database")
    return rel if rel in JSON_FILES or is_database else None


def main() -> None:
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    archive = root / "raw" / "spider_data.zip"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        print("downloading Spider (about 200 MB)...")
        urllib.request.urlretrieve(URL, archive)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest != SHA256:
        sys.exit(f"unexpected archive checksum {digest}")
    count = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            rel = None if info.is_dir() else wanted(info.filename)
            if rel:
                target = root / "spider" / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
                count += 1
    print(f"unpacked {count} files into {root / 'spider'}")


if __name__ == "__main__":
    main()
