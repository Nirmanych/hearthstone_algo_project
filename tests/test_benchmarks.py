"""Smoke test for experiments/run_benchmarks.py."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from experiments.run_benchmarks import main


class BenchmarksSmokeTests(unittest.TestCase):
    def test_quick_benchmark_produces_all_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            rc = main(
                [
                    "--quick",
                    "--seeds",
                    "1",
                    "--time-limit",
                    "2.0",
                    "--output-dir",
                    str(out_dir),
                ]
            )
            self.assertEqual(rc, 0)
            expected = (
                "real_standard.csv",
                "real_conquest.csv",
                "synthetic_scaling.csv",
                "fig1_real_standard.html",
                "fig2_conquest_pareto.html",
                "fig3_scaling.html",
                "SUMMARY.md",
            )
            for name in expected:
                path = out_dir / name
                self.assertTrue(path.exists(), f"Missing output {name}")
                self.assertGreater(path.stat().st_size, 0, f"Empty output {name}")


if __name__ == "__main__":
    unittest.main()
