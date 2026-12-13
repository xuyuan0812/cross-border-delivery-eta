"""Restore checksummed handoff archives and build a machine-local cache."""
import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def restore(root):
    manifest = json.loads((root / "artifacts/manifest.json").read_text())
    # Check every archive before changing the destination.
    for archive in manifest["archives"]:
        path = root / archive["path"]
        if path.stat().st_size != archive["size"] or digest(path) != archive["sha256"]:
            raise ValueError(f"Archive checksum mismatch: {path}. Run git lfs pull.")
        expected = archive["files"]
        with tarfile.open(path, "r:gz") as bundle:
            seen = set()
            for member in bundle:
                name = PurePosixPath(member.name)
                if name.is_absolute() or ".." in name.parts or not member.isfile():
                    raise ValueError(f"Unsafe archive entry: {member.name}")
                if member.name in seen or member.name not in expected:
                    raise ValueError(f"Unexpected archive entry: {member.name}")
                seen.add(member.name)
                info = expected[member.name]
                if member.size != info["size"]:
                    raise ValueError(f"Member size mismatch: {member.name}")
                destination = root / member.name
                if destination.resolve() != root.resolve().joinpath(*name.parts):
                    raise ValueError(f"Symlink in destination: {member.name}")
                if destination.exists() and digest(destination) != info["sha256"]:
                    raise ValueError(f"Existing file differs, preserve and inspect: {destination}")
            if seen != set(expected):
                raise ValueError(f"Missing archive entries: {path}")
    for archive in manifest["archives"]:
        with tarfile.open(root / archive["path"], "r:gz") as bundle:
            for member in bundle:
                destination = root / member.name
                if destination.exists():
                    continue
                destination.parent.mkdir(parents=True, exist_ok=True)
                temporary = destination.with_name(destination.name + ".handoff-part")
                try:
                    with bundle.extractfile(member) as source, temporary.open("xb") as target:
                        shutil.copyfileobj(source, target, 8 * 1024 * 1024)
                    if digest(temporary) != archive["files"][member.name]["sha256"]:
                        raise ValueError(f"Restored checksum mismatch: {member.name}")
                    temporary.replace(destination)
                finally:
                    temporary.unlink(missing_ok=True)
        print(f"Restored {len(archive['files'])} files from {archive['path']}", flush=True)


def build_local_cache(root):
    sys.path.insert(0, str(root))
    from f4.data import build_cache
    from f4.splits import load_config

    destination = root / "cache/data.duckdb"
    if destination.exists():
        raise ValueError("Cache already exists. Preserve or remove it explicitly before rebuilding.")
    data = root / "F4_包裹何时到_资料包/data"
    report = build_cache(
        data / "train_202608_0920.csv",
        data / "test_202609.csv",
        destination,
        root / "cache/local_data_quality.json",
        load_config()["expected_rows"],
    )
    if not report["passed"]:
        raise ValueError("Cache quality gate failed. Inspect cache/local_data_quality.json.")
    print("Local cache built. Historical reports preserved.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["restore", "build-cache"])
    args = parser.parse_args()
    if args.command == "restore":
        restore(ROOT)
    else:
        build_local_cache(ROOT)
