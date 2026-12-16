# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
#
# Copyright 2026 The NiPreps Developers <nipreps@gmail.com>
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
"""Pre-fetch the TemplateFlow files the tests use, before xdist workers race for them."""

from templateflow.api import get

get("Fischer344", desc=None, suffix="T2w")
get("MNI152Lin", resolution=2, desc=None, suffix="T1w")
get("MNI152Lin", resolution=2, desc="brain", suffix="mask")
get("MNI152NLin6Asym", resolution=2, desc="LR", suffix="T1w")
get("MNI152NLin2009aAsym", resolution=1, desc="brain", suffix="mask")
get("MNI152NLin2009aAsym", resolution=1, suffix="T1w")
get("MNI152NLin2009aAsym", resolution=1, label="WM", suffix="probseg")
get("OASIS30ANTs", resolution=1, desc=None, suffix="T1w")
get("OASIS30ANTs", resolution=1, desc="brain", suffix="mask")
get("OASIS30ANTs", resolution=1, label="brain", suffix="probseg")
get("OASIS30ANTs", resolution=1, desc="BrainCerebellumRegistration", suffix="mask")
get("OASIS30ANTs", resolution=1, desc="4", suffix="dseg")
get("fsLR", density="32k", suffix="inflated", extension=[".surf.gii"])
