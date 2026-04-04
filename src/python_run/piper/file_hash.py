import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Union

DEFAULT_HASH_ALGORITHM = "sha256"


def get_file_hash(
    path: Union[str, Path],
    bytes_per_chunk: int = 8192,
    algorithm: str = DEFAULT_HASH_ALGORITHM,
) -> str:
    """Hash a file in chunks using the requested algorithm."""
    try:
        path_hash = hashlib.new(algorithm)
    except ValueError as err:
        raise ValueError(f"Unsupported hash algorithm: {algorithm}") from err

    with open(path, "rb") as path_file:
        chunk = path_file.read(bytes_per_chunk)
        while chunk:
            path_hash.update(chunk)
            chunk = path_file.read(bytes_per_chunk)

    return path_hash.hexdigest()


# -----------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", nargs="+")
    parser.add_argument("--dir", help="Parent directory")
    parser.add_argument(
        "--algorithm",
        default=DEFAULT_HASH_ALGORITHM,
        help="Hash algorithm to use (default: sha256)",
    )
    args = parser.parse_args()

    if args.dir:
        args.dir = Path(args.dir)

    hashes = {}
    for path_str in args.file:
        path = Path(path_str)
        path_hash = get_file_hash(path, algorithm=args.algorithm)
        if args.dir:
            path = path.relative_to(args.dir)

        hashes[str(path)] = path_hash

    json.dump(hashes, sys.stdout)


if __name__ == "__main__":
    main()
