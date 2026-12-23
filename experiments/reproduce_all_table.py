"""Run every case's formal reproduce_table entry point.

This is the batch entry point for paper-table reproduction.  The individual
case scripts remain responsible for their own configuration and result files;
this module only selects the cases, forwards common overrides, and reports
failures without hiding them.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    "stokes_disk",
    "annulus_hodge",
    "periodic_brinkman",
    "two_wire",
    "oseen_two_hole",
    "mhd_shell",
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce tables for all configured cases")
    parser.add_argument("--cases", help="comma-separated case names; defaults to all six cases")
    parser.add_argument("--device", help="forwarded device, for example cpu or cuda:0")
    parser.add_argument("--seeds", help="forwarded seed sequence, for example 2026-2030")
    parser.add_argument("--sizes", help="forwarded scalar size sequence for applicable cases")
    parser.add_argument("--widths", help="forwarded annulus width sequence")
    parser.add_argument("--config-dir", type=Path, default=ROOT / 'config')
    parser.add_argument("--dry-run", action="store_true", help="show commands without solving")
    plotting = parser.add_mutually_exclusive_group()
    plotting.add_argument('--plot', dest='plot', action='store_true')
    plotting.add_argument('--no-plot', dest='plot', action='store_false')
    parser.set_defaults(plot=None)
    args = parser.parse_args()

    selected = CASES if not args.cases else tuple(x.strip() for x in args.cases.split(",") if x.strip())
    unknown = [case for case in selected if case not in CASES]
    if unknown:
        parser.error(f"unknown case(s): {', '.join(unknown)}; choices: {', '.join(CASES)}")

    failures: list[tuple[str, int]] = []
    for case in selected:
        command = [
            sys.executable,
            str(Path("experiments") / case / "reproduce_table.py"),
            "--config",
            str(args.config_dir.resolve() / f"{case}.json"),
        ]
        if args.device:
            command += ["--device", args.device]
        if args.seeds:
            command += ["--seeds", args.seeds]
        if args.plot is not None:
            command += ['--plot' if args.plot else '--no-plot']
        if args.widths and case == "annulus_hodge":
            command += ["--widths", args.widths]
        if args.sizes and case in {"mhd_shell", "oseen_two_hole", "periodic_brinkman", "two_wire"}:
            command += ["--sizes", args.sizes]

        print(f"\n===== reproduce table: {case} =====", flush=True)
        if args.dry_run:
            print(subprocess.list2cmdline(command), flush=True)
            continue
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode:
            failures.append((case, result.returncode))
            print(f"[FAILED] {case} (exit code {result.returncode})", flush=True)
        else:
            print(f"[OK] {case}", flush=True)

    if failures:
        print("\nFailed cases:", ", ".join(f"{case} (code {code})" for case, code in failures), flush=True)
        return 1
    print("\nDry-run command plans generated." if args.dry_run else
          "\nAll requested reproduce_table runs completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
