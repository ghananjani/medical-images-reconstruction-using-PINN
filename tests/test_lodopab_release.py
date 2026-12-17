"""Offline ZIP and HDF5 fixtures for the bounded release audit."""
import io
import sys
import zipfile
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np
import pytest

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "scripts"), *sys.path]):
    import audit_lodopab_release as audit


def make_archive(bad_row, hdf):
    with h5py.File(hdf, "w") as f:
        data = f.create_dataset("data", shape=(128, 2, 2), dtype="f")
        data[bad_row] = np.nan
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as bundle:
        # The last logical shard need not be last in physical ZIP order.
        for i in [27, *range(27)]:
            payload = hdf.read_bytes() if i == 27 else bytes(4096)
            bundle.writestr(f"ground_truth_validation_{i:03d}.hdf5", payload)
    return stream.getvalue()


@pytest.mark.parametrize("bad_row", [65, 66])
def test_final_shard_padding(tmp_path, monkeypatch, bad_row):
    name = "ground_truth_validation.zip"
    raw = make_archive(bad_row, tmp_path / "original.hdf5")
    ranges = []

    def read_range(path, size, start, stop, release):
        ranges.append((start, stop))
        with path.open("ab") as stream:
            stream.write(raw[start:stop])

    monkeypatch.setitem(audit.SIZES, name, len(raw))
    monkeypatch.setattr(audit, "_download_range", read_range)
    monkeypatch.setattr(audit, "IMAGE_SHAPE", (2, 2))
    if bad_row == 65:
        with pytest.raises(ValueError, match="Non-finite"):
            audit.directory(tmp_path, name, validation_tail=True)
    else:
        result = audit.directory(tmp_path, name, validation_tail=True)
        assert result["checked"] == {"shards": 1, "finite_rows": 66}
    assert len(ranges) == 2
    assert sum(stop - start for start, stop in ranges) < len(raw)


def test_persistent_audit_retains_archives(tmp_path, monkeypatch):
    downloads = tmp_path / "downloads"
    downloads.mkdir()
    existing = downloads / "ground_truth_validation.zip"
    existing.write_bytes(b"fixture")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["audit", "--downloads", str(downloads)])
    monkeypatch.setattr(audit, "load_patient_ids", lambda root: {})
    monkeypatch.setattr(audit, "fetch", lambda root, name: root / name)
    monkeypatch.setattr(audit, "scan", lambda *args: {})
    audit.main()
    assert existing.read_bytes() == b"fixture"
