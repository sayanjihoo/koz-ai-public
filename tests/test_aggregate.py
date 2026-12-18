import csv
from pathlib import Path
import unittest


class AggregateTests(unittest.TestCase):
    def test_report_counts_and_paired_difference(self):
        p = Path(__file__).resolve().parents[1] / "results/v145_aggregate.csv"
        with p.open(newline="") as f:
            rows = {(r["model"], r["input_resolution"]): r for r in csv.DictReader(f)}
        self.assertEqual(len(rows), 4)
        for r in rows.values():
            self.assertEqual((r["small_n"], r["positive_n"], r["negative_n"]), ("52", "206", "2"))
        v320 = rows["V8-R1", "320"]
        v512 = rows["V8-R1", "512"]
        b512 = rows["Balance", "512"]
        self.assertEqual(int(v320["small_zero_overlap"]) - int(v512["small_zero_overlap"]), 11)
        self.assertEqual(int(v512["negative_fp_pixels"]) - int(b512["negative_fp_pixels"]), 75340)
        self.assertEqual(int(b512["positive_zero_overlap"]) - int(v512["positive_zero_overlap"]), 7)
