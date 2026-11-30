from __future__ import annotations

import hashlib
import io
import shutil
import tarfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LINQS = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"
MIRROR = "https://raw.githubusercontent.com/tkipf/pygcn/master/data/cora/{}"
FILES = ("cora.content", "cora.cites", "README")


def from_linqs():
    with urllib.request.urlopen(LINQS, timeout=60) as r:
        data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            name = Path(m.name).name
            if name in FILES:
                with tar.extractfile(m) as src, open(RAW / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def from_mirror():
    for name in FILES:
        urllib.request.urlretrieve(MIRROR.format(name), RAW / name)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_source(url: str):
    lines = [f"source: {url}",
             f"accessed (UTC): {datetime.now(timezone.utc):%Y-%m-%d %H:%M}",
             "sha256:"]
    lines += [f"  {sha256(RAW / name)}  {name}" for name in FILES]
    (RAW / "SOURCE.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    try:
        from_linqs()
        url = LINQS
    except Exception as e:
        print(f"LINQS download failed ({e}); falling back to pygcn mirror")
        from_mirror()
        url = MIRROR.format("*")
    write_source(url)


if __name__ == "__main__":
    main()
