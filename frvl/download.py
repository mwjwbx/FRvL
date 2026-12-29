"""Download the inference tensors, verifying each before installing it."""
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from tempfile import NamedTemporaryFile
from shutil import copyfileobj

URL = 'https://github.com/mwjwbx/FRvL/releases/download/burgers-v1/'


def main():
    directory = Path('weights')
    directory.mkdir(exist_ok=True)
    manifest = json.loads(Path(__file__).with_name('burgers.json').read_text())
    for name, digest in manifest['files'].items():
        path = directory / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
            continue
        print('Downloading', name, flush=True)
        with NamedTemporaryFile(dir=directory, delete=False) as out:
            temp = Path(out.name)
            try:
                with urlopen(URL+name, timeout=180) as src:
                    copyfileobj(src, out)
                out.close()
                if hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
                    raise ValueError(f'Checksum mismatch for {name}')
                temp.replace(path)
            finally:
                temp.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
