#!/usr/bin/env python3
"""RAM/swap preflight guard for local Bilge inference on macOS.

Runs before bench/serve: reads `sysctl vm.swapusage` and `vm_stat`.
If swap_used > threshold (default 2048 MB) or available RAM
(free + inactive + speculative pages) < threshold (default 8192 MB),
a bf16/8bit request is downgraded to 4bit instead of thrashing swap
on a 32 GB machine shared with other projects. The child process is
started niced and receives the decision via BILGE_EFFECTIVE_QUANT.

Usage:
    python3 scripts/guard.py --quant bf16                 # report only
    python3 scripts/guard.py --quant bf16 --run -- python3 bench.py
    python3 scripts/guard.py --quant bf16 --strict        # exit 2, no downgrade
    python3 scripts/guard.py --quant bf16 --bypass        # conscious short test only

Exit codes: 0 ok (possibly downgraded), 2 blocked in --strict mode.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys

DEFAULT_MAX_SWAP_MB = 2048.0
DEFAULT_MIN_AVAILABLE_MB = 8192.0
LOWEST_QUANT = "4bit"


def normalize_quant(value: str) -> str:
    q = value.strip().lower().replace("-", "").replace("_", "")
    aliases = {"bf16": "bf16", "8bit": "8bit", "4bit": "4bit"}
    if q not in aliases:
        raise ValueError(f"unknown quant {value!r}; expected bf16, 8bit or 4bit")
    return aliases[q]


def _to_mb(amount: float, unit: str) -> float:
    factor = {"K": 1 / 1024, "M": 1.0, "G": 1024.0}.get(unit.upper(), 1.0)
    return amount * factor


def parse_swapusage_text(text: str) -> dict[str, float]:
    """Parse `sysctl vm.swapusage` output into MB values."""
    out: dict[str, float] = {}
    for key in ("total", "used", "free"):
        m = re.search(rf"{key}\s*=\s*([\d.]+)\s*([KMG])", text)
        if m:
            out[key] = _to_mb(float(m.group(1)), m.group(2))
    if "used" not in out:
        raise ValueError(f"cannot parse swapusage output: {text!r}")
    return out


def parse_vmstat_text(text: str, page_size: int) -> dict[str, float]:
    """Parse `vm_stat` output; available = free + inactive + speculative pages."""
    pages: dict[str, int] = {}
    for name in ("free", "inactive", "speculative", "active", "wired down"):
        m = re.search(rf"Pages {re.escape(name)}:\s+(\d+)\.", text)
        if m:
            pages[name] = int(m.group(1))
    missing = {"free", "inactive", "speculative"} - pages.keys()
    if missing:
        raise ValueError(f"vm_stat output missing pages: {sorted(missing)}")
    scale = page_size / (1024 * 1024)
    return {
        "free_mb": pages["free"] * scale,
        "available_mb": (pages["free"] + pages["inactive"] + pages["speculative"]) * scale,
    }


def collect_metrics() -> dict[str, float]:
    swap = subprocess.run(
        ["sysctl", "vm.swapusage"], capture_output=True, text=True, check=True
    ).stdout
    page_size = int(
        subprocess.run(
            ["sysctl", "-n", "hw.pagesize"], capture_output=True, text=True, check=True
        ).stdout.strip()
    )
    vmstat = subprocess.run(
        ["vm_stat"], capture_output=True, text=True, check=True
    ).stdout
    metrics = parse_swapusage_text(swap)
    metrics.update(parse_vmstat_text(vmstat, page_size))
    return metrics


def decide(
    metrics: dict[str, float],
    requested: str,
    max_swap_mb: float = DEFAULT_MAX_SWAP_MB,
    min_available_mb: float = DEFAULT_MIN_AVAILABLE_MB,
    bypass: bool = False,
    strict: bool = False,
) -> dict:
    """Pure decision logic (unit-testable; no syscalls)."""
    requested = normalize_quant(requested)
    reasons: list[str] = []
    if metrics["used"] > max_swap_mb:
        reasons.append(f"swap_used {metrics['used']:.0f}MB > {max_swap_mb:.0f}MB")
    if metrics["available_mb"] < min_available_mb:
        reasons.append(
            f"available_ram {metrics['available_mb']:.0f}MB < {min_available_mb:.0f}MB"
        )
    base = {
        "requested_quant": requested,
        "swap_used_mb": round(metrics["used"], 1),
        "swap_total_mb": round(metrics.get("total", 0.0), 1),
        "available_mb": round(metrics["available_mb"], 1),
        "free_mb": round(metrics.get("free_mb", 0.0), 1),
        "max_swap_mb": max_swap_mb,
        "min_available_mb": min_available_mb,
        "bypass": bypass,
        "strict": strict,
        "reasons": reasons,
    }
    if bypass:
        return {**base, "action": "allow_bypass", "allowed": True,
                "effective_quant": requested, "downgraded": False,
                "warnings": ["guard bypassed by explicit --bypass; short test only"]}
    if not reasons:
        return {**base, "action": "allow", "allowed": True,
                "effective_quant": requested, "downgraded": False, "warnings": []}
    if requested == LOWEST_QUANT:
        return {**base, "action": "allow", "allowed": True,
                "effective_quant": requested, "downgraded": False,
                "warnings": ["already at lowest quant (4bit); continuing despite pressure"]}
    if strict:
        return {**base, "action": "block", "allowed": False,
                "effective_quant": LOWEST_QUANT, "downgraded": True, "warnings": []}
    return {**base, "action": "downgrade", "allowed": True,
            "effective_quant": LOWEST_QUANT, "downgraded": True, "warnings": []}


def run_child(command: list[str], effective_quant: str, nice_level: int) -> int:
    env = dict(os.environ)
    env["BILGE_EFFECTIVE_QUANT"] = effective_quant
    command = [c.replace("{quant}", effective_quant) for c in command]
    nice = shutil.which("nice")
    if nice and nice_level > 0:
        command = [nice, "-n", str(nice_level), *command]
    return subprocess.run(command, env=env).returncode


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quant", default="bf16",
                        help="requested quant: bf16 | 8bit | 4bit (default bf16)")
    parser.add_argument("--max-swap-mb", type=float, default=DEFAULT_MAX_SWAP_MB)
    parser.add_argument("--min-available-mb", type=float, default=DEFAULT_MIN_AVAILABLE_MB)
    parser.add_argument("--bypass", action="store_true",
                        help="skip guard (conscious short test only)")
    parser.add_argument("--strict", action="store_true",
                        help="exit 2 instead of downgrading to 4bit")
    parser.add_argument("--nice", type=int, default=10, help="nice level for child (default 10)")
    parser.add_argument("--json", action="store_true", help="print decision as one JSON object")
    parser.add_argument("--run", action="store_true", help="launch command after --, niced")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)

    try:
        requested = normalize_quant(args.quant)
    except ValueError as exc:
        parser.error(str(exc))
    decision = decide(
        collect_metrics(), requested,
        max_swap_mb=args.max_swap_mb,
        min_available_mb=args.min_available_mb,
        bypass=args.bypass,
        strict=args.strict,
    )
    if args.json:
        print(json.dumps(decision))
    else:
        print(f"swap_used={decision['swap_used_mb']}MB/{decision['swap_total_mb']}MB "
              f"available={decision['available_mb']}MB free={decision['free_mb']}MB")
        for reason in decision["reasons"]:
            print(f"guard: {reason}")
        for warning in decision["warnings"]:
            print(f"guard: WARNING {warning}")
        print(f"action={decision['action']} requested={decision['requested_quant']} "
              f"effective_quant={decision['effective_quant']} downgraded={decision['downgraded']}")
    if not decision["allowed"]:
        return 2
    if args.run:
        command = args.command[1:] if args.command[:1] == ["--"] else args.command
        if not command:
            parser.error("--run requires a command after --")
        return run_child(command, decision["effective_quant"], args.nice)
    return 0


if __name__ == "__main__":
    sys.exit(main())
