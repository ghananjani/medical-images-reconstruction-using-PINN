"""Verify official ZIPs one at a time, without retaining images or patient IDs."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import h5py
import numpy as np

from download_lodopab import RELEASE, SIZES, _download_range, download_file
from stage_lodopab import CHECKSUMS, archive_members

from medreconlab.lodopab import (
    DATASET_DOI, IMAGE_SHAPE, OBSERVATION_SHAPE, ROWS_PER_SHARD,
    SPLIT_SIZES, _check_shard_layout, load_patient_ids,
)


def fetch(root, name):
    path = root / name
    download_file(path, SIZES[name])
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, lambda: hashlib.md5(usedforsecurity=False))
    if digest.hexdigest() != CHECKSUMS[name]:
        raise ValueError(f"Incorrect release digest for {name}")
    print(f"{name}: verified {path.stat().st_size} bytes, MD5 {digest.hexdigest()}", flush=True)
    return path


def scan(path, split, kind):
    shape = IMAGE_SHAPE if kind == "ground_truth" else OBSERVATION_SHAPE
    total = 0
    with zipfile.ZipFile(path) as bundle:
        members = archive_members(bundle, path.stem)
        for name in sorted(members):
            count = min(ROWS_PER_SHARD, SPLIT_SIZES[split] - total)
            shard = path.parent / name
            with bundle.open(members[name]) as source, shard.open("xb") as target:
                shutil.copyfileobj(source, target)
            with h5py.File(shard, "r") as handle:
                data = handle["data"]
                _check_shard_layout(shard, data, count, shape, kind == "ground_truth")
                if not np.issubdtype(data.dtype, np.number):
                    raise ValueError(f"Non-numeric data in {name}")
                for i in range(0, count, 8):
                    batch = np.asarray(data[i:min(i + 8, count)], dtype=np.float32)
                    if not np.isfinite(batch).all():
                        raise ValueError(f"Non-finite data in {name} near row {i}")
            shard.unlink()
            total += count
    if total != SPLIT_SIZES[split]:
        raise ValueError(f"Incomplete {path.name}")
    print(f"{path.name}: {len(members)} shards and {total} finite rows", flush=True)
    return {"shards": len(members), "finite_rows": total}


def directory(root, name):
    """Read only the final 64 KiB. This cannot verify archive checksums or pixels."""
    path = root / name
    size = SIZES[name]
    offset = size - 65536
    with path.open("xb") as stream:
        stream.truncate(offset)  # sparse prefix preserves absolute ZIP offsets
    _download_range(path, size, offset, size, RELEASE)
    with zipfile.ZipFile(path) as bundle:
        if bundle.start_dir < offset:
            raise ValueError(f"ZIP directory exceeds the requested tail for {name}")
        members = archive_members(bundle, path.stem)
        result = {"shards": len(members), "archive_bytes": size,
                  "unpacked_bytes": sum(entry.file_size for entry in members.values())}
    path.unlink()
    print(name, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directories-only", action="store_true")
    quick = parser.parse_args().directories_only
    report = {"doi": DATASET_DOI, "scope": "directories" if quick else "full",
              "release_md5": {k: v for k, v in CHECKSUMS.items()
                              if not quick or k.endswith(".csv")}, "archives": {}}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for name in CHECKSUMS:
            if name.endswith(".csv"):
                fetch(root, name)
        ids = load_patient_ids(root)
        report["patients"] = {split: len(set(values)) for split, values in ids.items()}
        for split in ("validation", "test"):
            for kind in ("ground_truth", "observation"):
                name = f"{kind}_{split}.zip"
                if quick:
                    report["archives"][name] = directory(root, name)
                    continue
                path = fetch(root, name)
                report["archives"][path.name] = scan(path, split, kind)
                path.unlink()
    print(json.dumps(report, indent=2))
    Path("release-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
