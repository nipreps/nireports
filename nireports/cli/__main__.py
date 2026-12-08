"""Assemble existing NiReports reportlets from the command line."""

import argparse
from pathlib import Path


def main(argv=None):
    """Parse arguments and build a report with the existing assembler."""
    parser = argparse.ArgumentParser(prog="python -m nireports.cli", description=__doc__)
    parser.add_argument("reportlets_dir", type=Path, help="Directory containing reportlets")
    parser.add_argument("out_dir", type=Path, help="Directory for the assembled report")
    parser.add_argument("--bootstrap-file", type=Path, help="YAML report configuration")
    parser.add_argument("--subject", help="BIDS subject label, with or without sub-")
    parser.add_argument("--session", help="BIDS session label, with or without ses-")
    parser.add_argument("--run-uuid", help="Run identifier for the report metadata")
    args = parser.parse_args(argv)
    if not args.reportlets_dir.is_dir():
        parser.error(f"reportlets directory does not exist: {args.reportlets_dir}")
    if args.bootstrap_file is not None and not args.bootstrap_file.is_file():
        parser.error(f"bootstrap file does not exist: {args.bootstrap_file}")
    if args.bootstrap_file is None and not args.subject:
        parser.error("--subject is required with the default report configuration")

    from nireports.assembler.report import Report

    filters = {name: getattr(args, name) for name in ("subject", "session") if getattr(args, name)}
    report = Report(
        args.out_dir,
        args.run_uuid,
        bootstrap_file=args.bootstrap_file,
        reportlets_dir=args.reportlets_dir,
        **filters,
    )
    return report.generate_report()


if __name__ == "__main__":
    raise SystemExit(main())
