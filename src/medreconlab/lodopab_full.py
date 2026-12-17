"""Run from the repository root with python -m medreconlab.lodopab_full.

Install both lodopab and lodopab-reference extras. Place the pinned reference.pt
in data/lodopab. Repeat unchanged after interruption. Use --report-only to
audit existing results without downloading or reconstructing images.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from . import lodopab as lab
from .lodopab_reference import CHECKPOINT_SHA256

ROOT = Path("data/lodopab")
BUDGETS = [1, 2, 3, 5, 8, 12, 16, 24, 32]
METRICS = ["psnr", "ssim", "mae", "rmse", "relative_l2_residual", "reconstruction_s"]
VALID = Path("outputs/lodopab_validation_full")
TEST = Path("outputs/lodopab_test_full")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compare(path, expected, keys):
    actual = pd.read_csv(path).set_index(keys).sort_index()
    pd.testing.assert_frame_equal(actual, expected.set_index(keys).sort_index(),
                                  check_dtype=False, check_exact=False, rtol=1e-9, atol=1e-10)


def audit(folder, split, ids, frozen=None):
    meta = json.loads((folder / "manifest.json").read_text())
    n = lab.SPLIT_SIZES[split]
    expected = dict(split=split, scope="full_split", n_slices=n, backend="astra_cpu",
                    n_patients=len(set(ids)), indices=list(range(n)),
                    patient_mapping_sha256=lab._patient_mapping_digest(ids))
    for key, value in expected.items():
        require(meta[key] == value, f"{split}: invalid {key}")
    if split == "validation":
        require(meta["validation_iterations"] == BUDGETS, "Unexpected sweep")
        methods = ["fbp"] + [f"cgls_{i}" for i in BUDGETS]
    else:
        require(frozen and meta["validation_selection"] == frozen, "Selection mismatch")
        require(meta["reference_reconstructors"]["weights_sha256"] == CHECKPOINT_SHA256,
                "Unexpected U-Net weights")
        k = frozen["record"]["selected_iterations"]
        require(meta["cgls_iterations"] == k, "Wrong test budget")
        methods = ["fbp", "cgls", "fbp_reference", "fbp_unet_reference"]

    rows = pd.read_csv(folder / "per_slice.csv", float_precision="round_trip")
    keys = pd.MultiIndex.from_product([methods, range(n)], names=["method", "index"])
    indexed = rows.set_index(["method", "index"], verify_integrity=True)
    require(indexed.sort_index().index.equals(keys.sort_values()), "Incomplete method coverage")
    require(rows.split.eq(split).all() and
            np.array_equal(indexed.loc[keys].patient_id, np.tile(ids, len(methods))),
            "Wrong split or patient assignment")
    require(np.isfinite(rows[METRICS]).all().all(), "Non-finite measurement")
    patients = rows.groupby(["method", "patient_id"])[METRICS].mean()
    compare(folder / "per_patient.csv", patients.reset_index(), ["method", "patient_id"])
    means = patients.groupby("method").mean()
    summary = rows.groupby("method")[METRICS].mean().add_suffix("_slice_mean")
    summary = summary.join(means.add_suffix("_patient_mean"))
    summary["n_slices"], summary["n_patients"] = n, len(set(ids))
    compare(folder / "summary.csv", summary.reset_index(), ["method"])
    for baseline, filename in [("fbp", "paired_vs_fbp.csv"),
                               ("fbp_reference", "paired_vs_hann_fbp.csv")]:
        if baseline in methods:
            compare(folder / filename, lab._paired_patient_deltas(patients, baseline),
                    ["method", "baseline", "metric"])
    if split == "validation":
        compare(folder / "validation_sensitivity.csv",
                lab._validation_sensitivity(patients, BUDGETS), ["excluded_patient_id"])
    return means.loc[methods], meta


def verify_winner(means, record):
    winner = max(BUDGETS, key=lambda i: (means.loc[f"cgls_{i}", "psnr"], -i))
    require(record["candidates"] == BUDGETS and record["selected_iterations"] == winner
            and np.isclose(record["selected_score"], means.loc[f"cgls_{winner}", "psnr"],
                           atol=1e-10, rtol=1e-9), "Validation winner mismatch")


def run_split(split, folder, *options):
    downloads = ROOT / "downloads"
    args = ["--downloads", downloads, "--split", split]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")

    def run(*cmd):
        subprocess.run(cmd, check=True, env=env)

    run(sys.executable, "scripts/download_lodopab.py", *args)
    run(sys.executable, "scripts/stage_lodopab.py", *args, "--output", ROOT)
    cli = ["medrecon-lodopab", "--root", ROOT, "--split", split, "--all"]
    run(*cli, "--check-data")
    run(*cli, "--resume", "--backend", "astra_cpu", "--output", folder, *options)


def report(validation, test, frozen):
    fig = Figure(figsize=(11, 4), layout="constrained")
    left, right = fig.subplots(1, 2)
    left.plot(BUDGETS, validation.psnr.iloc[1:], marker="o")
    left.set(xlabel="CGLS iterations", ylabel="Patient mean PSNR (dB)", title="Validation")
    right.barh(test.index, test.psnr)
    right.set(xlabel="Patient mean PSNR (dB)", title="Official test")
    fig.savefig(TEST / "comparison.png", dpi=160)
    lines = ["# LoDoPaB-CT", "", "Each patient contributes equally after averaging slices.",
             "Earlier pilots inspected some official test cases. Interpret results accordingly.",
             "", f"Frozen CGLS iterations {frozen['record']['selected_iterations']}",
             "", "Validation selection SHA-256 " + frozen["sha256"], "", "![PSNR](comparison.png)"]
    for title, frame in [("Validation", validation), ("Test", test)]:
        lines += ["", "## " + title, "", "| Method | PSNR (dB) | SSIM | Seconds per slice |",
                  "|---|---:|---:|---:|"]
        for name, row in frame.iterrows():
            lines.append(f"| {name} | {row.psnr:.3f} | {row.ssim:.4f} | "
                         f"{row.reconstruction_s:.3f} |")
    lines += ["", "## Paired patient differences", "",
              "| Method | Baseline | Metric | Difference | Bootstrap 95% CI |",
              "|---|---|---|---:|---:|"]
    for filename in ["paired_vs_fbp.csv", "paired_vs_hann_fbp.csv"]:
        for row in pd.read_csv(TEST / filename).itertuples():
            lines.append(f"| {row.method} | {row.baseline} | {row.metric} | "
                         f"{row.mean_delta:.4f} | [{row.ci95_low:.4f}, {row.ci95_high:.4f}] |")
    (TEST / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    execute = not parser.parse_args().report_only
    selection = VALID / "selection.json"
    weights = ROOT / "reference.pt"
    if execute:
        run_split("validation", VALID, "--validation-iterations", *map(str, BUDGETS))
    ids = lab.load_patient_ids(ROOT)
    validation, vm = audit(VALID, "validation", ids["validation"])
    frozen = lab.load_frozen_selection(selection, ids["validation"], "astra_cpu")
    verify_winner(validation, frozen["record"])
    if execute:
        with weights.open("rb") as stream:
            require(hashlib.file_digest(stream, "sha256").hexdigest() == CHECKPOINT_SHA256,
                    "Invalid reference.pt")
        run_split("test", TEST, "--frozen-selection", selection, "--reference-checkpoint", weights)
    test, tm = audit(TEST, "test", ids["test"], frozen)
    require(vm["versions"] == tm["versions"], "Software versions differ")
    report(validation, test, frozen)


if __name__ == "__main__":
    main()
