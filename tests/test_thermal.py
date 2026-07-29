import math
import unittest
from pathlib import Path
from xml.etree import ElementTree

from thermal import Reading, fit, plot, read_trace, report


def trace(ambient=12, difference=20, tau=15):
    return [Reading(t, ambient + difference * math.exp(-t/tau)) for t in (0, 2, 7, 15, 24)]


class ThermalTests(unittest.TestCase):
    def test_exact_decay(self):
        m = fit(trace(), 12)
        self.assertAlmostEqual(m.tau, 15)
        self.assertAlmostEqual(m.initial_c, 32)
        self.assertAlmostEqual(m.rmse_c, 0)
        self.assertAlmostEqual(m.crossing(22), 15 * math.log(2))

    def test_exact_heating(self):
        m = fit(trace(50, -30, 12), 50)
        self.assertAlmostEqual(m.tau, 12)
        self.assertAlmostEqual(m.predict(m.crossing(44)), 44)

    def test_initial_and_asymptote(self):
        m = fit(trace(), 12)
        self.assertAlmostEqual(m.crossing(m.initial_c), 0)
        for target in (12, 11, 45, float("nan")):
            with self.assertRaises(ValueError):
                m.crossing(target)

    def test_bad_data(self):
        for rows in [trace()[:2], trace()[1:], trace() + [Reading(30, 12)],
                     trace() + [Reading(30, 10)], trace() + [Reading(24, 15)],
                     trace() + [Reading(40, math.nan)]]:
            with self.assertRaises(ValueError):
                fit(rows, 12)

    def test_moving_away(self):
        with self.assertRaises(ValueError):
            fit([Reading(0, 2), Reading(1, 5), Reading(2, 10)], 0)

    def test_example(self):
        rows = read_trace(Path("examples/cup.csv"))
        m = fit(rows, 21)
        result = report(m, rows, 35)
        self.assertTrue(result["extrapolated"])
        self.assertAlmostEqual(result["target_min"], 30.727, places=3)
        self.assertAlmostEqual(m.predict(10), 60.393, places=3)
        ElementTree.fromstring(plot(m, rows, result))

    def test_heating_example(self):
        rows = read_trace(Path("examples/warming.csv"))
        m = fit(rows, 23)
        self.assertFalse(report(m, rows, 20)["extrapolated"])
        self.assertAlmostEqual(m.crossing(20), 20.124, places=3)
        ElementTree.fromstring(plot(m, rows, report(m, rows)))

    def test_cli_no_crossing(self):
        import subprocess
        import sys

        run = subprocess.run([sys.executable, "thermal.py", "examples/cup.csv",
                              "--ambient", "21", "--target", "20"], capture_output=True)
        self.assertEqual(run.returncode, 2)
        self.assertNotIn(b"Traceback", run.stderr)
