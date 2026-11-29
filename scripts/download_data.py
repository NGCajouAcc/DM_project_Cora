import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
LINQS = "https://linqs-data.soe.ucsc.edu/public/lbc/cora.tgz"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    print("Downloading from", LINQS)
    with urllib.request.urlopen(LINQS, timeout=60) as r:
        data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m in tar.getmembers():
            name = Path(m.name).name
            if name in ("cora.content", "cora.cites", "README"):
                with tar.extractfile(m) as src, open(RAW / name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
    print("Saved raw files to", RAW)


if __name__ == "__main__":
    main()
