# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html

from importlib.metadata import version as get_version

# -- Project information -----------------------------------------------------

project = "nireports"
copyright = "2023, The NiPreps Developers"
author = "The NiPreps Developers"

# The full version, including alpha/beta/rc tags
release = get_version("nireports")


# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
    "sphinx.ext.apidoc",
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "nipype.sphinxext.apidoc",
]

# Accept custom section names to be parsed for numpy-style docstrings
# of parameters (read by nipype.sphinxext.apidoc).
napoleon_use_param = False
napoleon_custom_sections = [
    ("Inputs", "Parameters"),
    ("Outputs", "Parameters"),
    ("Attributes", "Parameters"),
    ("Mandatory Inputs", "Parameters"),
    ("Optional Inputs", "Parameters"),
]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
# sphinx.ext.apidoc always writes api/modules.rst; api.rst lists the
# packages itself.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store", "api/modules.rst"]


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "furo"

# -- Extension configuration -------------------------------------------------

apidoc_modules = [
    {
        "path": "../nireports",
        "destination": "api",
        "exclude_patterns": [
            "../nireports/conftest.py",
            "../nireports/*/tests/*",
            "../nireports/tests/*",
            "../nireports/data/*",
            "../nireports/testing.py",
        ],
        "separate_modules": True,
        "module_first": True,
        "max_depth": 1,
    },
]

# -- Options for intersphinx extension ---------------------------------------

# Example configuration for intersphinx: refer to the Python standard library.
intersphinx_mapping = {
    "bids": ("https://bids-standard.github.io/pybids/", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
    "nibabel": ("https://nipy.org/nibabel/", None),
    "nipype": ("https://nipype.readthedocs.io/en/latest/", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "pandas": ("https://pandas.pydata.org/pandas-docs/dev", None),
    "python": ("https://docs.python.org/3/", None),
    "scipy": ("https://docs.scipy.org/doc/scipy/", None),
    "smriprep": ("https://www.nipreps.org/smriprep/", None),
    "surfplot": ("https://surfplot.readthedocs.io/en/latest/", None),
    "templateflow": ("https://www.templateflow.org/python-client", None),
}
intersphinx_timeout = 10
