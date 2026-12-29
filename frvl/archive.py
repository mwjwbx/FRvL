"""Fetch named FRvL artifacts from versioned GitHub releases with SHA-256 verification."""

import argparse
import hashlib
import json
import shutil
import tempfile
import time
import zipfile
from pathlib import Path
from urllib.request import urlopen
from urllib.error import HTTPError
from http.client import IncompleteRead

URL = "https://github.com/mwjwbx/FRvL/releases/download/"

INDEX = json.loads(Path(__file__).with_name("checkpoints.json").read_text())


def valid(file, info):
    if not file.is_file() or file.stat().st_size != info["size"]:
        return False
    digest = hashlib.sha256()
    with file.open("rb") as data:
        for chunk in iter(lambda: data.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest() == info["sha256"]


def fetch_part(tag, part, cache):
    path = cache / part["name"]
    if valid(path, part):
        return path
    for attempt in range(4):
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as tmp:
            temp = Path(tmp.name)
            try:
                print("Downloading", path.name, flush=True)
                with urlopen(URL + tag + "/" + path.name, timeout=300) as src:
                    shutil.copyfileobj(src, tmp, length=1024**2)
                tmp.close()
                if not valid(temp, part):
                    raise OSError(f"Size or SHA-256 mismatch for {path.name}")
                temp.replace(path)
                return path
            except (OSError, IncompleteRead) as exc:
                if attempt == 3 or (isinstance(exc, HTTPError) and exc.code == 404):
                    raise
                time.sleep(2**attempt)
            finally:
                temp.unlink(missing_ok=True)


def fetch(row, directory, offline=False):
    final = directory / row["filename"]
    if valid(final, row):
        return final
    if final.exists():
        raise ValueError(f"{final} differs from the release. Move it aside before retrying.")
    if offline:
        raise FileNotFoundError(final)
    cache = directory / (".parts-" + row["sha256"])
    cache.mkdir(parents=True, exist_ok=True)
    # Keep complete verified pieces across interruptions. Stream into a new file
    # on the same filesystem, so the final name always denotes a complete model.
    parts = [fetch_part(row["tag"], part, cache) for part in row["parts"]]
    with tempfile.NamedTemporaryFile(dir=directory, delete=False) as dst:
        temp = Path(dst.name)
        try:
            for path in parts:
                with path.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1024**2)
            dst.close()
            if not valid(temp, row):
                raise ValueError(f"Final SHA-256 mismatch for {final}")
            temp.replace(final)
        finally:
            temp.unlink(missing_ok=True)
    for path in parts:
        path.unlink()
    cache.rmdir()
    return final


def inspect(path, row):
    if row["format"] == "Orbax":
        with zipfile.ZipFile(path) as z:
            prefix = "best_ckpt/" + row["step"] + "/"
            if (
                len(z.namelist()) != row["file_count"]
                or any(not s.startswith(prefix) or ".." in Path(s).parts for s in z.namelist())
                or z.testzip() is not None
            ):
                raise ValueError(f"Bad Orbax archive {path}")
    else:
        import torch

        state = torch.load(path, map_location="meta", weights_only=True, mmap=True)
        if len(state) != row["tensors"] or not all(
            isinstance(v, torch.Tensor) for v in state.values()
        ):
            raise ValueError(f"Bad tensor dictionary {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="*", help="Model identifiers from --list")
    select = p.add_mutually_exclusive_group()
    select.add_argument("--list", action="store_true", help="List identifiers without downloading")
    select.add_argument(
        "--all", action="store_true", help="Download the full archive (about 14 GB)"
    )
    select.add_argument("--tag", choices=sorted({row["tag"] for row in INDEX.values()}))
    p.add_argument("--directory", type=Path, default=Path("weights"))
    p.add_argument("--offline", action="store_true", help="Require existing files and verify them")
    p.add_argument(
        "--inspect", action="store_true", help="Also inspect tensors or test ZIP members"
    )
    args = p.parse_args()
    if args.names and (args.all or args.tag or args.list):
        p.error("Select individual names or one group")
    if args.list or not (args.all or args.names or args.tag):
        for n, r in INDEX.items():
            print(f"{n:59s} {r['tag']:13s} {r['size']/1e6:7.1f} MB")
        return
    missing = set(args.names) - set(INDEX)
    if missing:
        p.error("Unknown checkpoint(s) " + ", ".join(sorted(missing)))
    names = args.names or [n for n, r in INDEX.items() if args.all or r["tag"] == args.tag]
    for n in names:
        row = INDEX[n]
        path = fetch(row, args.directory, args.offline)
        if args.inspect:
            inspect(path, row)
        print("Verified", path, flush=True)


if __name__ == "__main__":
    main()
