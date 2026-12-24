from pathlib import Path

import nibabel as nb
import numpy as np
import pandas as pd


def _generate_raincloud_random_data(
    min_max,
    n_grp_samples,
    features_label,
    group_label,
    group_names,
    data_file,
    group_nans=None,
):
    rng = np.random.default_rng(1234)

    if group_nans is None:
        group_nans = [None] * len(min_max)

    # Create some random data in the [min_val, max_val) half-open interval
    values = np.array([])
    names = []
    for group_min_max, name, nans in zip(min_max, group_names, group_nans):
        min_val = group_min_max[0]
        max_val = group_min_max[1]
        range_size = max_val - min_val
        _values = rng.random(n_grp_samples) * range_size + min_val

        values = np.concatenate((values, _values), axis=0)
        names.extend([name] * n_grp_samples)

        if nans:
            values = np.concatenate((values, [np.nan] * nans), axis=0)
            names.extend([name] * nans)

    df = pd.DataFrame(np.vstack([values, names]).T, columns=[features_label, group_label])

    df.to_csv(data_file, sep="\t")


def _write_image(path: Path, shape):
    data = np.zeros(shape, dtype=float)
    # Keep a zero-valued background and a central foreground with spatial
    # intensity variation; scale each frame so 4D images vary over time.
    region = tuple(slice(n // 5, 4 * n // 5) for n in shape[:3])
    spatial_shape = data[region].shape[:3]
    foreground = np.linspace(1.0, 2.0, int(np.prod(spatial_shape))).reshape(spatial_shape)

    if len(shape) == 4:
        frame_scales = np.linspace(0.8, 1.2, shape[3])
        data[region] = foreground[..., np.newaxis] * frame_scales
    else:
        data[region] = foreground

    img = nb.Nifti1Image(data, np.eye(4))
    img.to_filename(path)
    return path
