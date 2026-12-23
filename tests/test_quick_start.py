"""Exercise a small CPU solve and the same CSV writer used by the table scripts."""
from contextlib import redirect_stdout
import csv
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from experiments.run_common import CaseRunner
from linear_solver import least_squares
from result_output import SweepWriter


class QuickStartTests(unittest.TestCase):
    def test_least_squares(self):
        A = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)
        expected = A.new_tensor([1., -2.])
        for backend in ("torch", "scipy"):
            with self.subTest(backend=backend):
                actual = least_squares(A, A @ expected, backend=backend)
                torch.testing.assert_close(actual, expected)

    def test_stokes_and_csv(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        cfg = json.loads((ROOT / "config/stokes_disk.json").read_text())
        widths = {"m_u": 40, "m_p": 20}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runner = CaseRunner("stokes_disk", cfg, device="cpu", root=root)
            with redirect_stdout(io.StringIO()):
                row = runner.solve("AD3O-RaNN", widths, seed=2026, plot=False)
            out = root / "results/stokes_disk"
            SweepWriter(out, tuple(widths)).append(row)
            with (out / "sweep_summary.csv").open(encoding="utf-8-sig", newline="") as f:
                summary, = csv.DictReader(f)
            self.assertEqual(int(summary["n_seeds"]), 1)
            for key in ("error_u_rel_l2", "error_p_abs_l2", "error_psi_h2"):
                self.assertTrue(math.isfinite(row[key]))
                self.assertGreaterEqual(row[key], 0.)
                self.assertAlmostEqual(float(summary[key + "_rms"]), row[key])


if __name__ == "__main__":
    unittest.main()
