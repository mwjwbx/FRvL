"""Download the inference tensors, verifying each before installing it."""

import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from tempfile import NamedTemporaryFile
from shutil import copyfileobj

URL = "https://github.com/mwjwbx/FRvL/releases/download/"


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fields", action="store_true", help="Fetch the two 2D autoencoders instead of Burgers"
    )
    fields = parser.parse_args().fields
    release = "fields-v1" if fields else "burgers-v1"
    config = "fields.json" if fields else "burgers.json"
    directory = Path("weights")
    directory.mkdir(exist_ok=True)
    manifest = json.loads(Path(__file__).with_name(config).read_text())
    for name, digest in manifest["files"].items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        print("Downloading", name, flush=True)
        with NamedTemporaryFile(dir=directory, delete=False) as out:
            temp = Path(out.name)
            try:
                with urlopen(URL + release + "/" + name, timeout=180) as src:
                    copyfileobj(src, out)
                out.close()
                if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Checksum mismatch for {name}")
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
