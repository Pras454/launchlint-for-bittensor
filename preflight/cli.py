"""Command line interface.

Exit codes: 0 = PASS, 1 = FAIL (score under gate or a critical
finding), 2 = usage error with a human-readable message.
"""
import argparse
import os
import sys

from . import __version__
from .report import render_json, render_markdown
from .rules import RULES
from .scanner import ScanContext
from .scoring import build_report


def run_check(path, categories=None, fail_under=70):
    ctx = ScanContext(path)
    active = categories or list(RULES)
    findings = {name: RULES[name](ctx) for name in active}
    skipped = [name for name in RULES if name not in active]
    return build_report(path, __version__, findings, fail_under=fail_under, skipped=skipped)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="preflight",
        description="LaunchLint for Bittensor: static readiness and safety linter for Bittensor subnet repositories.",
        epilog="Example: preflight check ./my-subnet --fail-under 70 --format md",
    )
    parser.add_argument("--version", action="version", version=f"launchlint-for-bittensor {__version__}")
    sub = parser.add_subparsers(dest="command")
    check = sub.add_parser(
        "check", help="Check a subnet repo directory",
        epilog="Example: python -m preflight check fixtures/bad-subnet --format json",
    )
    check.add_argument("path", help="Path to the subnet repository to check")
    check.add_argument("--format", choices=("md", "json"), default="md")
    check.add_argument("--out", help="Write the report to this file instead of stdout")
    check.add_argument("--fail-under", type=float, default=70,
                       help="Minimum readiness score to pass (default 70)")
    check.add_argument("--category", action="append", choices=sorted(RULES),
                       help="Only run this category (repeatable)")
    check.add_argument("--summary", action="store_true",
                       help="Show only the top findings per category "
                            "(score, verdict and exit code unchanged)")
    args = parser.parse_args(argv)
    if args.command != "check":
        parser.print_help()
        return 2
    if not os.path.isdir(args.path):
        print(f"error: '{args.path}' is not an existing directory", file=sys.stderr)
        return 2
    report = run_check(args.path, categories=args.category, fail_under=args.fail_under)
    rendered = render_json(report) if args.format == "json" else render_markdown(report, summary=args.summary)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(rendered)
        summary = report.summary()
        print(f"score: {report.score:g}/100 (grade {report.grade})")
        print(f"findings: {summary['critical']} critical, {summary['high']} high, "
              f"{summary['medium']} medium, {summary['low']} low")
        print(f"verdict: {report.verdict} (report written to {args.out})")
    else:
        sys.stdout.write(rendered)
    return 0 if report.verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
