#!/usr/bin/env python3
"""Unpack the log archive into the logs folders of the repository."""

import argparse
import hashlib
import os
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDERS = ("sw/logs", "tvla/jetson/logs", "hw/sim/logs", "hw/rtl/logs")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path, help="carnevale-logs.tar.xz")
    archive = p.parse_args().archive
    want, count = {}, dict.fromkeys(FOLDERS, 0)
    with tarfile.open(archive, "r|xz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            data = tar.extractfile(member).read()
            if member.name == "SHA256SUMS":
                want = {name: digest for digest, name in (line.split("  ", 1) for line in data.decode().splitlines())}
                continue
            folder = next((f for f in FOLDERS if member.name.startswith(f + "/")), None)
            if folder is None or ".." in Path(member.name).parts:
                sys.exit(f"unexpected file in the archive: {member.name}")
            if hashlib.sha256(data).hexdigest() != want.pop(member.name, None):
                sys.exit(f"wrong checksum: {member.name}")
            path = ROOT / member.name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            os.utime(path, (member.mtime, member.mtime))
            count[folder] += 1
    if want:
        sys.exit(f"{len(want)} files are missing in the archive")
    for folder, n in count.items():
        print(f"{folder}: {n} files")


if __name__ == "__main__":
    main()
