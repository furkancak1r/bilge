#!/usr/bin/env python3
"""Unit tests for guard.decide / parsers (injected metrics, no syscalls)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import guard  # noqa: E402

OK = {"used": 500.0, "total": 5120.0, "available_mb": 16000.0, "free_mb": 4000.0}
SWAPPED = {"used": 4282.75, "total": 5120.0, "available_mb": 16000.0, "free_mb": 4000.0}
LOW_RAM = {"used": 500.0, "total": 5120.0, "available_mb": 4000.0, "free_mb": 1000.0}


class DecideTest(unittest.TestCase):
    def test_ok_keeps_bf16(self):
        d = guard.decide(OK, "bf16")
        self.assertEqual(d["effective_quant"], "bf16")
        self.assertFalse(d["downgraded"])
        self.assertTrue(d["allowed"])

    def test_swap_over_2gb_downgrades_bf16_and_8bit(self):
        for q in ("bf16", "8bit"):
            d = guard.decide(SWAPPED, q)
            self.assertEqual(d["effective_quant"], "4bit", q)
            self.assertTrue(d["downgraded"], q)
            self.assertTrue(d["allowed"], q)
            self.assertTrue(any("swap_used" in r for r in d["reasons"]), q)

    def test_low_ram_downgrades(self):
        d = guard.decide(LOW_RAM, "bf16")
        self.assertEqual(d["effective_quant"], "4bit")
        self.assertTrue(any("available_ram" in r for r in d["reasons"]))

    def test_already_4bit_stays_and_warns(self):
        d = guard.decide(SWAPPED, "4bit")
        self.assertEqual(d["effective_quant"], "4bit")
        self.assertFalse(d["downgraded"])
        self.assertTrue(d["allowed"])
        self.assertTrue(d["warnings"])

    def test_strict_blocks_instead_of_downgrading(self):
        d = guard.decide(SWAPPED, "bf16", strict=True)
        self.assertFalse(d["allowed"])
        self.assertEqual(d["action"], "block")

    def test_bypass_keeps_requested(self):
        d = guard.decide(SWAPPED, "bf16", bypass=True)
        self.assertEqual(d["effective_quant"], "bf16")
        self.assertEqual(d["action"], "allow_bypass")
        self.assertTrue(d["allowed"])

    def test_quant_aliases_normalized(self):
        self.assertEqual(guard.normalize_quant("8-bit"), "8bit")
        self.assertEqual(guard.normalize_quant("BF16"), "bf16")
        with self.assertRaises(ValueError):
            guard.normalize_quant("fp32")


class ParseTest(unittest.TestCase):
    def test_parse_swapusage(self):
        text = "vm.swapusage: total = 5120.00M  used = 4282.75M  free = 837.25M  (encrypted)"
        out = guard.parse_swapusage_text(text)
        self.assertAlmostEqual(out["used"], 4282.75)
        self.assertAlmostEqual(out["total"], 5120.0)

    def test_parse_vmstat_available(self):
        text = (
            "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            "Pages free: 1000.\nPages active: 5000.\n"
            "Pages inactive: 2000.\nPages speculative: 500.\n"
        )
        out = guard.parse_vmstat_text(text, page_size=16384)
        # (1000 + 2000 + 500) pages * 16384 B / 1048576 = 54.6875 MB available
        self.assertAlmostEqual(out["available_mb"], 54.6875)
        self.assertAlmostEqual(out["free_mb"], 15.625)


if __name__ == "__main__":
    unittest.main(verbosity=2)
