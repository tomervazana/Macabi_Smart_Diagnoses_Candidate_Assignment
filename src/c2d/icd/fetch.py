"""Fetch and unpack the official ICD-10-CM release.

Network access happens here and only here, during the image build. The serving path
never calls this. If the CDC FTP is unreachable, drop the zip into data/raw/ by hand and
this becomes a no-op.
"""
from __future__ import annotations

import urllib.request
import zipfile
from pathlib import Path

from c2d import config

#: members of icd10cm-table-and-index-2027.zip that we actually parse
WANTED = {
    "icd10cm-tabular_-2027.xml": config.TABULAR_XML,
    "icd10cm-index-2027.xml": config.INDEX_XML,
}


def download(url: str = config.ICD_ZIP_URL, dest: Path | None = None) -> Path:
    dest = dest or config.ICD_ZIP
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"using cached {dest} ({dest.stat().st_size/1e6:.1f} MB)")
        return dest
    print(f"downloading {url}")
    with urllib.request.urlopen(url, timeout=300) as resp, open(dest, "wb") as fh:
        fh.write(resp.read())
    print(f"saved {dest} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


def extract(zip_path: Path | None = None) -> None:
    zip_path = zip_path or config.ICD_ZIP
    with zipfile.ZipFile(zip_path) as zf:
        members = {Path(n).name: n for n in zf.namelist()}
        for name, target in WANTED.items():
            if target.exists() and target.stat().st_size > 1_000_000:
                continue
            if name not in members:
                raise SystemExit(f"{name} not found in {zip_path}; members={sorted(members)}")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(members[name]))
            print(f"extracted {target.name} ({target.stat().st_size/1e6:.1f} MB)")


def _present(path) -> bool:
    return path.exists() and path.stat().st_size > 1_000_000


def ensure() -> None:
    """Make sure both XML files are on disk, downloading only if needed.

    The Alphabetic Index is needed as well as the Tabular List: it supplies the extra
    English synonyms per code that give each code several Hebrew surface forms.
    """
    if all(_present(t) for t in WANTED.values()):
        print("ICD-10-CM XML already present")
        return
    download()
    extract()


if __name__ == "__main__":
    ensure()
