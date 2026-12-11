# Copyright 2023 The NiPreps Developers <nipreps@gmail.com>
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# This interface was adapted from fMRIPrep's interfaces/reports.py.
"""Histogram reportlets for labeled image data."""

from nipype.interfaces.base import File, isdefined, traits

from nireports.interfaces.reporting.base import ReportingInterface, _SVGReportCapableInputSpec


class LabeledHistogramInputSpec(_SVGReportCapableInputSpec):
    in_file = File(exists=True, mandatory=True, desc="Image containing values to plot")
    label_file = File(exists=True, desc="Image with positive region labels")
    mapping = traits.Dict(desc="Mapping of integer region labels to display names")
    xlabel = traits.Str("image value", usedefault=True, desc="Histogram x-axis label")


class LabeledHistogram(ReportingInterface):
    """Save an SVG histogram of image values, optionally grouped by region."""

    input_spec = LabeledHistogramInputSpec

    def _generate_report(self):
        import nibabel as nb
        import numpy as np
        import seaborn as sns
        from matplotlib import pyplot as plt
        from nilearn.image import resample_to_img

        image = nb.load(self.inputs.in_file)
        data = image.get_fdata(dtype=np.float32)
        if data.ndim != 3:
            raise ValueError("The input image must be three-dimensional")
        finite = np.isfinite(data)
        if isdefined(self.inputs.label_file):
            label_image = nb.load(self.inputs.label_file)
            if label_image.ndim != 3:
                raise ValueError("The label image must be three-dimensional")
            labels = np.asanyarray(label_image.dataobj)
            if not (np.isfinite(labels).all() and np.equal(labels, np.trunc(labels)).all()):
                raise ValueError("The label image must contain finite integer labels")
            if label_image.shape != image.shape or not np.allclose(label_image.affine, image.affine):
                label_image = resample_to_img(label_image, image, interpolation="nearest")
                labels = np.asanyarray(label_image.dataobj)
            mapping = self.inputs.mapping if isdefined(self.inputs.mapping) else {}
            groups = {}
            for label in np.unique(labels[finite & (labels > 0)]):
                name = mapping.get(int(label), str(int(label)))
                if name in groups:
                    raise ValueError(f"Multiple region labels use the display name {name!r}")
                groups[name] = data[finite & (labels == label)]
            values = groups
        else:
            values = data[finite]
        if not len(values):
            raise ValueError("No finite image values are available to plot")

        with sns.axes_style("whitegrid"):
            figure, axes = plt.subplots()
            try:
                sns.histplot(values, bins=50, ax=axes)
                axes.set_xlabel(self.inputs.xlabel)
                figure.savefig(self._out_report)
            finally:
                plt.close(figure)
