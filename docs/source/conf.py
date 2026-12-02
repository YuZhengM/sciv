# Configuration file for the Sphinx documentation builder.

import sys
from pathlib import Path

HERE = Path(__file__).parent.parent
sys.path[:0] = [str(HERE.parent / "src"), str(HERE.parent)]

# -- Project information

project = 'SCIV'
copyright = '2026, Zheng-Min Yu'
author = 'Zheng-Min Yu'
repository_url = "https://github.com/YuZhengM/sciv"

release = '1.0.0'
version = '1.0.0'

autosummary_generate = True

# -- General configuration

extensions = [
    'sphinx.ext.duration',
    'sphinx.ext.doctest',
    'sphinx.ext.autodoc',
    'sphinx.ext.autosummary',
    'sphinx.ext.intersphinx',
    'sphinx.ext.napoleon',
    'sphinx_autodoc_typehints',
]

intersphinx_mapping = {
    'python': ('https://docs.python.org/3/', None),
}
intersphinx_disabled_domains = ['std']

templates_path = ['_templates']

# -- Options for HTML output

html_theme = 'sphinx_rtd_theme'

# -- Options for EPUB output
epub_show_urls = 'footnote'

autodoc_mock_imports = [
    "numpy",
    "pandas",
    "matplotlib",
    "matplotlib_venn",
    "seaborn",
    "scipy",
    "scanpy",
    "sklearn",
    "networkx",
    "palettable",
    "colormap",
    "easydev",
    "h5py",
    "hdf5plugin",
    "mudata",
    "PyComplexHeatmap",
    "statannotations",
    "magic",
    "leidenalg",
    "scvi",
    "requests",
    "yzm_file",
    "yzm_log",
    "harmonypy",
    "gseapy",
    "pysam",
    "anndata",
    "forceatlas2",
    "louvain",
    "snapatac2",
    "numba",
    "pynndescent",
    "fa2_modified",
    "psutil",
    "zarr",
    "adjustText",
]
