"""Sphinx configuration for VeQ."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "python"))

project = "VeQ"
author = "Thomas Davies and contributors"
copyright = "2026, Thomas Davies and contributors"

extensions = [
    "sphinx.ext.autodoc",  # API pages from docstrings
    "sphinx.ext.napoleon",  # understands Google-style docstrings
    "sphinx.ext.viewcode",  # "[source]" links
    "sphinx.ext.intersphinx",  # links to torch/python docs
    "sphinx.ext.mathjax",  # LaTeX in docs and ADRs
    "myst_parser",  # Markdown pages (ADRs)
    "sphinxcontrib.bibtex",  # references.bib (ADR-0014)
    "sphinxcontrib.mermaid",
]

myst_enable_extensions = ["dollarmath"]  # $\Omega$ in your ADRs
myst_fence_as_directive = ["mermaid"]
autodoc_mock_imports = ["veq._core"]  # docs build without compiling Rust
autodoc_typehints = "description"
bibtex_bibfiles = ["references.bib"]
intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "torch": ("https://pytorch.org/docs/stable", None),
}

html_theme = "furo"
html_title = "VeQ"
html_static_path = ["_static"]
html_favicon = "_static/logo/favicon.ico"
html_theme_options = {
    "light_logo": "logo/veq-logo-light.svg",
    "dark_logo": "logo/veq-logo-dark.svg",
    "sidebar_hide_name": True,  # the logo already says "VeQ"
}
