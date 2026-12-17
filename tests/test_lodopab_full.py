"""Exercise actual benchmark exports with a tiny mocked projector."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from medreconlab import lodopab_full as full
from medreconlab import lodopab_reference as ref

lab = full.lab


class FullRunTests(unittest.TestCase):
    def test_export_and_refuse_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.exercise(Path(tmp))

    def exercise(self, root):
        val, test = root / "val", root / "test"
        ids = {"validation": np.array([0, 0, 1]), "test": np.array([2, 3, 3])}
        image = np.arange(64, dtype=float).reshape(8, 8)
        ray = MagicMock(return_value=image)
        ray.domain.zero.return_value = image + 1
        ray.range.element.side_effect = np.asarray
        odl = MagicMock()
        odl.tomo.fbp_op.return_value = lambda x: x + 2
        methods = dict(fbp_reference=lambda x: x + 1, fbp_unet_reference=lambda x: x + 0.5)

        def trace(ray, x, budgets):
            return [(f"cgls_{i}", x + i, 0.1) for i in budgets]

        overrides = dict(SPLIT_SIZES=dict(validation=3, test=3),
                         PATIENT_RANGES=dict(validation=(0, 2), test=(2, 4)),
                         version=lambda _: "fixture", load_patient_ids=lambda _: ids,
                         make_ray_transform=lambda _: ray, _cgls_trace=trace,
                         load_pair=lambda *args: (image, image))
        reference = methods, {"weights_sha256": ref.CHECKPOINT_SHA256}
        with (patch.multiple(lab, **overrides), patch.dict(sys.modules, {"odl": odl}),
              patch.object(ref, "load_reference", return_value=reference),
              patch.multiple(full, VALID=val, TEST=test, ROOT=root),
              patch.object(sys, "argv", ["runner", "--report-only"])):
            lab.benchmark(root, val, "validation", validation_iterations=full.BUDGETS)
            lab.benchmark(root, test, "test", frozen_selection=val / "selection.json",
                          reference_checkpoint=root / "fixture.pt")
            full.main()
            self.assertIn("Frozen CGLS iterations 1", (test / "report.md").read_text())
            self.assertTrue((test / "comparison.png").stat().st_size)
            path = val / "per_slice.csv"
            rows = pd.read_csv(path)
            rows.iloc[:-1].to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                full.main()
            rows.loc[0, "ssim"] = np.inf
            rows.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                full.main()

    def test_tied_winner(self):
        means = pd.DataFrame({"psnr": 30.0}, index=[f"cgls_{i}" for i in full.BUDGETS])
        record = dict(selected_iterations=1, selected_score=30, candidates=full.BUDGETS)
        full.verify_winner(means, record)
        with self.assertRaisesRegex(ValueError, "winner"):
            full.verify_winner(means, dict(record, selected_iterations=2))
