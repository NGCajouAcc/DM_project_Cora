from __future__ import annotations

import argparse
import hashlib
import io
import tarfile
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LINQS_ZIP = "https://linqs-data.soe.ucsc.edu/public/datasets/cora/cora.zip"
LINQS_TGZ = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
MIRROR_PAGE = "https://github.com/tkipf/pygcn/tree/master/data/cora"
MIRROR = "https://raw.githubusercontent.com/tkipf/pygcn/master/data/cora/{}"  # raw files behind that page
EXPECTED_SHA256 = {
    "cora.content": "b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee",
    "cora.cites": "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e",
    "README": "ecfcfcdc830c6fe49a148c318044cd65d8335c9442c6ba5d9fba1bcee9bc7a0d",
}
FILES = tuple(EXPECTED_SHA256)


def extract_archive(data: bytes):
    """Write the three Cora files from a .zip or .tgz archive (any folder layout) into RAW."""
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            members = {Path(m).name: m for m in z.namelist()}
            for name in FILES:
                (RAW / name).write_bytes(z.read(members[name]))
    else:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
            members = {Path(m.name).name: m for m in tar.getmembers() if m.isfile()}
            for name in FILES:
                (RAW / name).write_bytes(tar.extractfile(members[name]).read())


def from_linqs() -> str:
    with urllib.request.urlopen(LINQS_ZIP, timeout=60) as r:
        extract_archive(r.read())
    return LINQS_ZIP


def from_file(path: Path) -> str:
    data = path.read_bytes()
    extract_archive(data)
    return LINQS_ZIP if data[:2] == b"PK" else LINQS_TGZ


def from_mirror() -> str:
    for name in FILES:
        urllib.request.urlretrieve(MIRROR.format(name), RAW / name)
    return MIRROR_PAGE


def write_source(source: str):
    lines = [f"source: {source}",
             f"accessed (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
             "sha256:"]
    ok = True
    for name in FILES:
        h = hashlib.sha256((RAW / name).read_bytes()).hexdigest()
        match = h == EXPECTED_SHA256[name]
        ok &= match
        lines.append(f"  {h}  {name}" + ("" if match else "  <-- UNEXPECTED HASH"))
    (RAW / "SOURCE.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if not ok:
        raise SystemExit("Hash mismatch: these files differ from the LINQS release used in the report.")
    print("all hashes match the LINQS release")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-file", type=Path, help="cora.zip or cora.tgz downloaded from LINQS in a browser")
    args = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    if args.from_file:
        source = from_file(args.from_file)
    else:
        try:
            source = from_linqs()
        except Exception as e:
            print(f"LINQS download failed ({e}); falling back to the pygcn mirror")
            source = from_mirror()
    write_source(source)


if __name__ == "__main__":
    main()