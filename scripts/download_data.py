from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LINQS = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
MIRROR = "https://raw.githubusercontent.com/tkipf/pygcn/master/data/cora/{}"
EXPECTED = {
    "cora.content": "b8ebed0fd45e53995abafd1b70cf6a9fcc8f86abc5826d69b97fe6ca46e9c8ee",
    "cora.cites": "ec1a372391b7f0f60a6aff0084e8abd8f19f0faa7e1f2441a41c492042d5945e",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def from_linqs():
    with urllib.request.urlopen(LINQS, timeout=60) as r:
        data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            name = Path(m.name).name
            if name in EXPECTED or name == "README":
                with tar.extractfile(m) as src, open(RAW / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def from_mirror():
    for name in list(EXPECTED) + ["README"]:
        urllib.request.urlretrieve(MIRROR.format(name), RAW / name)


def main(source: str):
    RAW.mkdir(parents=True, exist_ok=True)
    if source in ("linqs", "auto"):
        try:
            from_linqs()
            print("downloaded from", LINQS)
        except Exception as e:
            if source == "linqs":
                raise
            print(f"LINQS download failed ({e}); using mirror")
            from_mirror()
    else:
        from_mirror()
        print("downloaded from mirror", MIRROR.format(""))
    for name, h in EXPECTED.items():
        got = sha256(RAW / name)
        print(f"{name}: {'OK' if got == h else 'DIFFERENT from reported version'}  sha256={got}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["auto", "linqs", "mirror"], default="auto")
    main(ap.parse_args().source)
