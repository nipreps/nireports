from xml.etree import ElementTree

import nibabel as nb
import numpy as np
import pytest
import seaborn as sns

from nireports.interfaces.reporting.histogram import LabeledHistogram


def _save_image(path, data, affine=None):
    image = nb.Nifti1Image(np.asarray(data, dtype=np.float32), np.eye(4) if affine is None else affine)
    nb.save(image, path)
    return str(path)


def test_unlabeled_histogram_keeps_finite_signed_values(tmp_path, monkeypatch):
    captured = []
    original_histplot = sns.histplot

    def capture(values, **kwargs):
        captured.extend(values)
        return original_histplot(values, **kwargs)

    monkeypatch.setattr(sns, "histplot", capture)
    image = _save_image(tmp_path / "image.nii", np.array([0, -2, np.nan, -3]).reshape(2, 2, 1))
    report = LabeledHistogram(in_file=image, out_report=str(tmp_path / "plain.svg")).run()
    assert captured == [0, -2, -3]
    assert ElementTree.parse(report.outputs.out_report).getroot().tag.endswith("svg")


def test_labeled_histogram_resamples_affine(tmp_path):
    image = _save_image(tmp_path / "image.nii", np.arange(27).reshape(3, 3, 3))
    labels = np.ones((3, 3, 3))
    labels[1:] = 2
    affine = np.eye(4)
    affine[0, 3] = 1
    label_image = _save_image(tmp_path / "labels.nii", labels, affine)
    report_path = tmp_path / "regions.svg"
    LabeledHistogram(
        in_file=image,
        label_file=label_image,
        mapping={1: "region one", 2: "region two"},
        out_report=str(report_path),
    ).run()
    svg = report_path.read_text()
    assert "region one" in svg
    assert "region two" in svg


@pytest.mark.parametrize(
    ("labels", "message"),
    [(np.zeros((2, 2, 2, 1)), "three-dimensional"), (np.full((2, 2, 2), 1.5), "integer labels")],
)
def test_labeled_histogram_rejects_invalid_labels(tmp_path, labels, message):
    image = _save_image(tmp_path / "image.nii", np.ones((2, 2, 2)))
    label_image = _save_image(tmp_path / "labels.nii", labels)
    report = LabeledHistogram(in_file=image, label_file=label_image)
    with pytest.raises(ValueError, match=message):
        report.run()
