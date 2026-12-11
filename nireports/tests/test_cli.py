"""Regression tests for assembling existing reportlets from the CLI."""

import json

import pytest

from nireports.cli.__main__ import main


def test_default_report_with_bids_filters(tmp_path):
    reportlets = tmp_path / "reportlets"
    reportlets.mkdir()
    (reportlets / "dataset_description.json").write_text(
        json.dumps({"Name": "Synthetic reportlets", "BIDSVersion": "1.10.0"})
    )
    output = tmp_path / "reports"

    assert main([
        str(reportlets), str(output), "--subject", "sub-01", "--session", "ses-02",
        "--run-uuid", "example-run",
    ]) == 0
    report = output / "sub-01_ses-02.html"
    assert "Visual report for participant '01'" in report.read_text()


def test_rejects_missing_reportlets_directory(tmp_path, capsys):
    with pytest.raises(SystemExit) as err:
        main([str(tmp_path / "missing"), str(tmp_path), "--subject", "sub-01"])
    assert err.value.code == 2
    assert "reportlets directory does not exist" in capsys.readouterr().err
