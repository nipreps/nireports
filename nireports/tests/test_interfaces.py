# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2023 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# We support and encourage derived works from this project, please read
# about our expectations at
#
#     https://www.nipreps.org/community/licensing/
#
"""Tests plotting interfaces."""

import os
import re
from pathlib import Path
from shutil import copy

import nibabel as nb
import numpy as np
import pytest

from nireports.interfaces.fmri import FMRISummary
from nireports.interfaces.nuisance import (
    CompCorVariancePlot,
    ConfoundsCorrelationPlot,
    MotionCorrectionConfoundsPlot,
    RaincloudPlot,
)
from nireports.reportlets.nuisance import plot_raincloud
from nireports.tests.utils import _generate_raincloud_random_data, _write_image


def _smoke_test_report(report_interface, artifact_name):
    out_report = report_interface.run().outputs.out_file

    save_artifacts = os.getenv("SAVE_CIRCLE_ARTIFACTS")
    if save_artifacts:
        copy(out_report, os.path.join(save_artifacts, artifact_name))
    assert os.path.isfile(out_report), f'Report "{out_report}" does not exist'

    return out_report


def test_CompCorVariancePlot(datadir):
    """CompCor variance report test"""
    metadata_file = os.path.join(datadir, "confounds_metadata_test.tsv")
    cc_rpt = CompCorVariancePlot(metadata_files=[metadata_file], metadata_sources=["aCompCor"])
    _smoke_test_report(cc_rpt, "compcor_variance.svg")


@pytest.mark.parametrize("ignore_initial_volumes", [0, 1])
def test_ConfoundsCorrelationPlot(datadir, ignore_initial_volumes):
    """confounds correlation report test"""
    confounds_file = os.path.join(datadir, "confounds_test.tsv")
    cc_rpt = ConfoundsCorrelationPlot(
        confounds_file=confounds_file,
        reference_column="a",
        ignore_initial_volumes=ignore_initial_volumes,
    )
    _smoke_test_report(cc_rpt, f"confounds_correlation_{ignore_initial_volumes}.svg")


@pytest.mark.parametrize("orient", ["h", "v"])
@pytest.mark.parametrize("density", [True, False])
def test_RaincloudPlot(orient, density, tmp_path):
    """Raincloud plot report test"""
    features_label = "value"
    group_label = "group"
    group_names = ["group1", "group2"]
    min_val_grp1 = 0.3
    max_val_grp1 = 1.0
    min_max_group1 = (min_val_grp1, max_val_grp1)
    min_val_grp2 = 0.0
    max_val_grp2 = 0.6
    min_max_group2 = (min_val_grp2, max_val_grp2)
    min_max = [min_max_group1, min_max_group2]
    n_grp_samples = 250
    data_file = tmp_path / "data.tsv"

    _generate_raincloud_random_data(
        min_max, n_grp_samples, features_label, group_label, group_names, data_file
    )

    palette = "Set2"
    mark_nans = False
    rc_rpt = RaincloudPlot(
        data_file=data_file,
        group_name=group_label,
        feature=features_label,
        palette=palette,
        orient=orient,
        density=density,
        mark_nans=mark_nans,
    )
    _smoke_test_report(rc_rpt, f"raincloud_orient-{orient}_density-{density}.svg")


def test_RaincloudPlot_forwards_options(tmp_path, monkeypatch):
    """Check that every option of the interface reaches the plotting function."""
    options = {
        "upper_limit_value": 1.0,
        "upper_limit_color": "red",
        "lower_limit_value": 0.0,
        "lower_limit_color": "blue",
        "limit_offset": 0.5,
        "mark_nans": True,
        "nans_value": 2.0,
        "nans_color": "green",
    }
    data_file = tmp_path / "data.tsv"
    _generate_raincloud_random_data(
        [(0.3, 8.0), (-0.2, 0.6)],
        50,
        "value",
        "group",
        ["group1", "group2"],
        data_file,
        group_nans=[5, 0],
    )

    received = {}

    def _plot_raincloud(**kwargs):
        received.update(kwargs)
        return plot_raincloud(**kwargs)

    monkeypatch.setattr("nireports.interfaces.nuisance.plot_raincloud", _plot_raincloud)
    rc_rpt = RaincloudPlot(data_file=data_file, group_name="group", feature="value", **options)
    _smoke_test_report(rc_rpt, "raincloud_options.svg")
    assert {name: received.get(name) for name in options} == options


def test_FMRISummary(request, test_data_package, tmp_path, outdir):
    """Exercise the FMRISummary interface."""
    rng = request.node.rng

    in_func = test_data_package / "sub-ds205s03_task-functionallocalizer_run-01_bold_volreg.nii.gz"
    ntimepoints = nb.load(in_func).shape[-1]

    np.savetxt(
        tmp_path / "fd.txt",
        rng.normal(0.2, 0.2, ntimepoints - 1).T,
    )

    np.savetxt(
        tmp_path / "outliers.txt",
        rng.normal(0.2, 0.2, ntimepoints - 1).T,
    )

    np.savetxt(
        tmp_path / "dvars.txt",
        rng.normal(0.2, 0.2, (ntimepoints - 1, 2)),
    )

    interface = FMRISummary(
        in_func=str(in_func),
        in_segm=str(
            test_data_package / "sub-ds205s03_task-functionallocalizer_run-01_bold_parc.nii.gz"
        ),
        fd=str(tmp_path / "fd.txt"),
        outliers=str(tmp_path / "outliers.txt"),
        dvars=str(tmp_path / "dvars.txt"),
    )

    result = interface.run()

    if outdir is not None:
        copy(result.outputs.out_file, outdir / "fmriplot_nipype.svg")


def test_motion_plot_builds_svg(tmp_path, monkeypatch):
    uncorr_path = _write_image(tmp_path / "uncorr.nii.gz", (20, 20, 20, 2))
    corr_path = _write_image(tmp_path / "corr.nii.gz", (20, 20, 20, 2))

    call_count = {"count": 0}
    plot_calls = []

    class MockFigure:
        def savefig(self, buf, **kwargs):
            height = 10 if call_count["count"] % 2 == 0 else 6
            array = np.ones((height, 8, 3), dtype=np.uint8) * 255
            import imageio.v3 as iio

            # Write png bytes straight into the in-memory buffer
            png_bytes = iio.imwrite("<bytes>", array, extension=".png")
            buf.write(png_bytes)
            call_count["count"] += 1

    class MockAxes:
        def __init__(self, fig):
            self.figure = fig

    class MockDisplay:
        def __init__(self):
            fig = MockFigure()
            self.frame_axes = MockAxes(fig)

        def close(self):
            pass

    def fake_plot_epi(img, **kwargs):
        plot_calls.append(kwargs.copy())
        return MockDisplay()

    monkeypatch.setattr("nireports.reportlets.utils.plot_epi", fake_plot_epi)

    motion = MotionCorrectionConfoundsPlot()
    motion.inputs.corr_file = str(uncorr_path)
    motion.inputs.uncorr_file = str(corr_path)
    motion.inputs.duration = 0.05

    result = motion.run(cwd=tmp_path)
    svg_file = Path(result.outputs.out_file)

    svg_content = svg_file.read_text()
    assert "frame-0" in svg_content
    assert f"animation-delay: {motion.inputs.duration}s" in svg_content
    assert call_count["count"] == 4
    assert plot_calls[0]["vmin"] == plot_calls[1]["vmin"]
    assert plot_calls[0]["vmax"] == plot_calls[1]["vmax"]
    assert plot_calls[2]["vmin"] == plot_calls[3]["vmin"]
    assert plot_calls[2]["vmax"] == plot_calls[3]["vmax"]


def test_build_animation_includes_fd_plot(tmp_path, monkeypatch):
    uncorr_path = _write_image(tmp_path / "uncorr.nii.gz", (20, 20, 20, 3))
    corr_path = _write_image(tmp_path / "corr.nii.gz", (20, 20, 20, 3))
    fd_path = tmp_path / "fd.tsv"
    fd_path.write_text("FD\n0\n0\n")

    class MockFigure:
        def savefig(self, buf, **kwargs):
            array = np.ones((8, 8, 3), dtype=np.uint8) * 255
            import imageio.v3 as iio

            buf.write(iio.imwrite("<bytes>", array, extension=".png"))

    class MockAxes:
        def __init__(self, fig):
            self.figure = fig

    class MockDisplay:
        def __init__(self):
            fig = MockFigure()
            self.frame_axes = MockAxes(fig)

        def close(self):
            pass

    def fake_plot_epi(img, **kwargs):
        return MockDisplay()

    monkeypatch.setattr("nireports.reportlets.utils.plot_epi", fake_plot_epi)

    motion = MotionCorrectionConfoundsPlot()
    motion.inputs.uncorr_file = str(uncorr_path)
    motion.inputs.corr_file = str(corr_path)
    motion.inputs.fd_file = str(fd_path)
    motion.inputs.duration = 0.01

    result = motion.run(cwd=tmp_path)
    svg_file = Path(result.outputs.out_file)
    svg_content = svg_file.read_text()

    assert "fd-plot" in svg_content
    assert "FD (mm)" in svg_content
    assert "frame-2" not in svg_content  # limited to FD length


def test_MotionCorrectionConfoundsPlot(test_data_package, tmp_path):
    stem = "ds000114_sub-01_ses-test_desc-trunc_dwi"
    uncorr_path = test_data_package / f"{stem}_motion.nii.gz"
    corr_path = test_data_package / f"{stem}.nii.gz"
    fd_path = test_data_package / "motion_fd.tsv"

    motion = MotionCorrectionConfoundsPlot()
    motion.inputs.uncorr_file = str(uncorr_path)
    motion.inputs.corr_file = str(corr_path)
    motion.inputs.fd_file = str(fd_path)
    motion.inputs.duration = 0.05

    out_file = _smoke_test_report(motion, f"{stem}_hmc.svg")

    assert os.path.isfile(out_file)

    svg_content = Path(out_file).read_text()
    fd = np.loadtxt(fd_path, skiprows=1)
    n_frames = np.atleast_1d(fd).size

    assert "fd-plot" in svg_content
    assert "FD (mm)" in svg_content
    assert re.search(rf"\.frame-{n_frames - 1}\s*\{{", svg_content)
    assert not re.search(rf"\.frame-{n_frames}\s*\{{", svg_content)
