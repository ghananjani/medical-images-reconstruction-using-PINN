"""Verify LoDoPaB archives. Optional persistent downloads support full-scan resume."""
import argparse
import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path
from contextlib import nullcontext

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


def scan(path, split, kind, *, last_only=False):
    shape = IMAGE_SHAPE if kind == "ground_truth" else OBSERVATION_SHAPE
    total = 0
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(path) as bundle:
        members = archive_members(bundle, path.stem)
        names = sorted(members)
        if last_only:
            names = names[-1:]
            total = (len(members) - 1) * ROWS_PER_SHARD
        start = total
        for name in names:
            count = min(ROWS_PER_SHARD, SPLIT_SIZES[split] - total)
            shard = Path(tmp) / name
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
    print(f"{path.name}: {len(names)} shards and {total - start} finite rows", flush=True)
    return {"shards": len(names), "finite_rows": total - start}


def directory(root, name, *, validation_tail=False):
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
        if validation_tail:
            target = members[sorted(members)[-1]]
            begin = target.header_offset
            end = min([i.header_offset for i in bundle.infolist() if i.header_offset > begin]
                      + [bundle.start_dir])
    if validation_tail:
        # Fill just this member's local header and payload, retaining the central directory.
        part = root / "range" / name
        part.parent.mkdir(exist_ok=True)
        with path.open("r+b") as output:
            output.seek(begin)
            for pos in range(begin, end, 8 * 1024 * 1024):
                stop = min(pos + 8 * 1024 * 1024, end)
                _download_range(part, size, pos, stop, RELEASE)
                with part.open("rb") as source:
                    shutil.copyfileobj(source, output)
                part.unlink()
                print(f"{name}: {stop - begin}/{end - begin} member bytes", flush=True)
        result["last_member"] = target.filename
        result["crc32"] = f"{target.CRC:08x}"
        result["checked"] = scan(path, "validation", name.removesuffix("_validation.zip"),
                                 last_only=True)
    path.unlink()
    print(name, result, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--directories-only", action="store_true")
    mode.add_argument("--validation-tail", action="store_true")
    mode.add_argument("--downloads", type=Path, help="Retain full ZIPs and resume partial files")
    mode.add_argument("--archive", choices=sorted(k for k in CHECKSUMS if k.endswith(".zip")))
    args = parser.parse_args()
    quick = args.directories_only or args.validation_tail
    scope = "validation_tail" if args.validation_tail else "directories" if quick else "full"
    if args.archive:
        scope = "single_archive"
    report = {"doi": DATASET_DOI, "scope": scope,
              "release_md5": {k: v for k, v in CHECKSUMS.items()
                              if k.endswith(".csv") or (not quick and args.archive in (None, k))}, "archives": {}}
    storage = nullcontext(args.downloads) if args.downloads else tempfile.TemporaryDirectory()
    with storage as tmp:
        root = Path(tmp)
        root.mkdir(parents=True, exist_ok=True)
        for name in CHECKSUMS:
            if name.endswith(".csv"):
                fetch(root, name)
        ids = load_patient_ids(root)
        report["patients"] = {split: len(set(values)) for split, values in ids.items()}
        for split in ("validation", "test"):
            for kind in ("ground_truth", "observation"):
                name = f"{kind}_{split}.zip"
                if args.archive and name != args.archive:
                    continue
                if quick:
                    report["archives"][name] = directory(
                        root, name, validation_tail=args.validation_tail and split == "validation"
                    )
                    continue
                path = fetch(root, name)
                report["archives"][path.name] = scan(path, split, kind)
                if not args.downloads:
                    path.unlink()
    print(json.dumps(report, indent=2))
    Path("release-audit.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
