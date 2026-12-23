"""CPU checks for the two-wire harmonic fit and the MHD trial spaces."""
import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from examples.mhd_shell import solve_set as mhd
from examples.two_wire import problem as wire


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_default_dtype, torch.get_default_dtype())
        torch.set_default_dtype(torch.float64)

    def test_two_wire_boundary_fit(self):
        geometry = wire.TwoHoleDiskGeometry()
        cloud = wire.make_shared_point_cloud(17, 24, 12, geometry)
        cfg = wire.HarmonicADRANNConfig(
            m=12, ad_steps=1, assembly_chunk=11, eval_chunk=9,
            verify_mc=25, verify_outer=30, verify_hole=15,
        )
        model, history, metrics = wire.build_and_solve_harmonic_model(
            geometry, cloud.interior, cloud.boundary, cfg,
        )
        self.assertEqual(metrics["harmonic_matrix_shape"], [48, 13])
        targets = wire.boundary_targets(cloud.boundary)
        raw = model.raw_potentials(cloud.boundary.points)
        A, b = wire._system(model.source_model, cloud.boundary, cfg)
        torch.testing.assert_close(b, targets)
        torch.testing.assert_close(A @ model.coefficients, raw)
        periods = wire.circulation_matrix(model, cloud.boundary)
        torch.testing.assert_close(periods, torch.eye(2))
        self.assertEqual(len(history), 2)
        for row in history:
            self.assertLess(max(row["omega_pde"]), 1e-10)
        # Changing the diagnostic points cannot change the optimized sources.
        other, _, _ = wire.build_and_solve_harmonic_model(
            geometry, cloud.interior[:3], cloud.boundary, cfg,
        )
        torch.testing.assert_close(other.coefficients, model.coefficients)
        torch.testing.assert_close(other.source_model.sources(), model.source_model.sources())

    def test_mhd_rows_and_objective(self):
        for method in mhd.INTERNAL_METHODS:
            with self.subTest(method=method):
                self.check_mhd(method)

    def check_mhd(self, method):
        cfg = json.loads((ROOT / "config/mhd_shell.json").read_text())
        cfg.update(m_u=6, m_B=6, m_p=4)
        cfg["quadrature"]["flux"] = [4, 4]
        case = mhd.load_change_case(cfg["problem"])
        model = mhd.Model(case, cfg, method, 2026, torch.device("cpu"))
        gen = torch.Generator().manual_seed(2026)
        xi = mhd.random_interior(case, 9, model.device, generator=gen)
        xb, nb = mhd.random_boundary(case, 4, model.device, generator=gen)
        xq, wq = model.quadrature("volume", [4, 5, 4])
        model.p.set_mean_quadrature(xq, wq, case.volume)
        args = (model, xi, xb, nb, xq, wq)
        cfg["chunking"]["assembly_chunk_size"] = 0
        A, b = mhd.assemble(*args)
        direct = method == "AD_direct"
        expected = (8 * len(xi) + 7 * len(xb) if direct else 6 * len(xi)) + 1
        self.assertEqual(A.shape, (expected, mhd.column_counts(model)[-1]))
        flux, target = mhd.global_rows(model, xq, wq)
        torch.testing.assert_close(A[-1:], flux)
        torch.testing.assert_close(b[-1:], target)
        if direct:
            trace = model.boundary_trace(xb, nb).reshape(-1)
            start = 8 * len(xi) + len(xb)
            torch.testing.assert_close(b[start:start + trace.numel()], cfg["weights"]["curl_trace"] * trace)
        else:
            B, _ = model.magnetic(xb, "trace")
            bn, ct = mhd.trace_rows(B, nb)
            # Expanded degree-18 polynomials lose precision near the outer wall.
            # Check the basis and analytic data separately, before weighting.
            for v in (bn, ct, model.boundary_trace(xb, nb)):
                self.assertLess(v.abs().max().item(), 2e-8)
        # Chunking may permute the component rows. Compare the quadratic forms.
        cfg["chunking"]["assembly_chunk_size"] = 5
        Ac, bc = mhd.assemble(*args)
        self.assertEqual(Ac.shape, A.shape)
        c = torch.linspace(-0.1, 0.1, A.shape[1])
        ridge = 1e-6
        loss = (A @ c - b).square().sum()
        torch.testing.assert_close(loss, (Ac @ c - bc).square().sum())
        objective = mhd.adaptive_objective(*args, c, ridge=ridge)
        self.assertAlmostEqual(objective / float(loss + ridge * c.square().sum()), 1.0, places=11)


if __name__ == "__main__":
    unittest.main()
