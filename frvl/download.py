"""Download the inference tensors, verifying each before installing it."""

import json
from pathlib import Path
from .archive import INDEX, fetch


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
        row = INDEX[Path(name).stem]
        if (row["tag"], row["filename"], row["sha256"]) != (release, name, digest):
            raise ValueError(f"Catalog and configuration disagree for {name}")
        fetch(row, directory)


if __name__ == "__main__":
    main()
