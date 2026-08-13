#!/usr/bin/env python3
"""Download the FI-2010 CSV mirror used by this project."""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path


FILES = {
    "FI2010_train.csv": {
        "url": "https://huggingface.co/datasets/shanehans/FI2010/resolve/main/FI2010_train.csv?download=true",
        "sha256": "53e86cb52a15a50f266a6b41532bd74e54f5cb11da288981d9aa2ecc0bc611ca",
    },
    "FI2010_test.csv": {
        "url": "https://huggingface.co/datasets/shanehans/FI2010/resolve/main/FI2010_test.csv?download=true",
        "sha256": "fa01243fcae34e4146d6ffbed1d5f4d3f35a06afdd608c22f68f56255360d4e5",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    temporary = destination.with_suffix(destination.suffix + ".part")
    with urllib.request.urlopen(url) as response, temporary.open("wb") as output:
        total = int(response.headers.get("Content-Length", 0))
        transferred = 0
        while chunk := response.read(1024 * 1024):
            output.write(chunk)
            transferred += len(chunk)
            if total:
                print(
                    f"\r{destination.name}: {100 * transferred / total:5.1f}%",
                    end="",
                    flush=True,
                )
    print()
    temporary.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for filename, metadata in FILES.items():
        destination = args.output_dir / filename
        if destination.exists() and not args.force:
            print(f"Using existing {destination}")
        else:
            print(f"Downloading {filename}")
            download(metadata["url"], destination)

        observed = sha256(destination)
        if observed != metadata["sha256"]:
            print(
                f"Checksum mismatch for {destination}: expected "
                f"{metadata['sha256']}, got {observed}",
                file=sys.stderr,
            )
            return 1
        print(f"Verified {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
