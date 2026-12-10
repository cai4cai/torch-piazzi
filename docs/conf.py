"""Sphinx configuration for the piazzi documentation."""

from __future__ import annotations

import json
import shutil
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

import piazzi

DOCS = Path(__file__).resolve().parent
ROOT = DOCS.parent

project = "piazzi"
author = "CAI4CAI"
copyright = "CAI4CAI"
release = piazzi.__version__
version = release

extensions = [
    "myst_nb",  # Markdown pages (MyST) and the executed notebooks
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]

exclude_patterns = ["_build", "jupyter_execute", "**.ipynb_checkpoints"]
# Every cross-reference must resolve (with -W, CI fails on a broken one).
nitpicky = True

# -- Markdown and notebooks -------------------------------------------------------------
myst_enable_extensions = ["colon_fence", "dollarmath", "deflist"]
myst_heading_anchors = 3
# The notebooks are committed with their outputs and executed by CI (scripts/execute_notebooks.py),
# so the docs render the stored outputs rather than running them again.
nb_execution_mode = "off"
# Markdown outputs (tables shown with IPython.display.Markdown) are parsed as MyST, like the pages, rather than
# plain CommonMark, which has no tables or math.
nb_render_markdown_format = "myst"


def _copy_notebooks() -> None:
    """Copy ``notebooks/*.ipynb`` into ``docs/examples/``: Sphinx only reads files under ``docs/``.

    Old copies are removed first, so a renamed or deleted notebook leaves no stale page behind.
    """
    target = DOCS / "examples"
    for old in target.glob("*.ipynb"):
        old.unlink()
    for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
        shutil.copy2(nb, target / nb.name)


_copy_notebooks()


class BenchmarkReports(SphinxDirective):
    """Read archived runs at build time and embed them in the themed page."""

    def run(self):
        from piazzi.benchmark._report import render_report

        archive = DOCS / "benchmarks"
        self.env.note_dependency(archive)
        reports = []
        for directory in sorted(path for path in archive.glob("*") if path.is_dir()):
            self.env.note_dependency(directory)
            for source in sorted(directory.glob("*.json")):
                self.env.note_dependency(source)
                reports.append((directory.name, json.loads(source.read_text(encoding="utf-8"))))
        if not reports:
            from piazzi.benchmark._cli import main

            with TemporaryDirectory(dir=self.env.doctreedir) as temp:
                sample = Path(temp) / "smoke.json"
                # The CLI reports a bad run with argparse's exit; say instead which directive needed the sample.
                try:
                    status = main(["run", "--smoke", "--runner", "Offline smoke sample", "--out", str(sample)])
                except SystemExit as err:
                    status = err.code
                if status != 0:
                    raise self.error(
                        f"no report in {archive} and the smoke sample run failed (status {status}): "
                        "run `python -m piazzi.benchmark run --smoke --out smoke.json` to see why"
                    )
                reports.append(("Smoke sample", json.loads(sample.read_text(encoding="utf-8"))))

        panels = []
        presets = {"mgh_settings": "MGH", "bal_settings": "BAL", "nist_settings": "NIST"}
        for version_label, report in reports:
            # One machine can archive several presets: name each report by its runner and its preset.
            preset = next((name for key, name in presets.items() if report["run"].get(key)), None)
            runner = escape(report["run"]["runner"] + (f" · {preset}" if preset else ""))
            version_label = escape(version_label)
            panels.append(
                f'<section data-version="{version_label}" data-runner="{runner}">'
                f"<h2>{version_label} — {runner}</h2>{render_report(report, themed=True)}</section>"
            )
        html = (
            "<div data-benchmark-reports><div data-benchmark-selectors hidden>"
            "<label>piazzi version <select data-benchmark-version></select></label> "
            "<label>Runner and problems <select data-benchmark-runner></select></label></div>"
            + "\n".join(panels)
            + "</div>"
        )
        return [nodes.raw("", html, format="html")]


def _benchmark_assets(app, pagename, templatename, context, doctree):
    """Load the report's script and stylesheet (shared with the standalone report) on the Benchmarks page only."""
    if pagename == "benchmark-reports":
        app.add_css_file("report.css")
        app.add_js_file("report.js", loading_method="defer")
        app.add_js_file("benchmark-reports.js", loading_method="defer")


def setup(app):
    """Register the benchmark report renderer."""
    app.add_directive("benchmark-reports", BenchmarkReports)
    app.connect("html-page-context", _benchmark_assets)


# -- API reference --------------------------------------------------------------------
autodoc_member_order = "bysource"
# The docstrings give each argument's type, PyTorch style, so autodoc doesn't repeat the annotations.
autodoc_typehints = "none"
autodoc_default_options = {"members": True, "show-inheritance": True}
napoleon_google_docstring = True
napoleon_numpy_docstring = True
napoleon_use_rtype = False
# Link the short type names of PyTorch-style docstrings ("x (Tensor, optional): ...").
napoleon_preprocess_types = True
napoleon_type_aliases = {
    "Tensor": ":class:`torch.Tensor`",
    "Callable": ":class:`~collections.abc.Callable`",
    "Any": ":data:`~typing.Any`",
    "Manifold": ":class:`piazzi.Manifold`",
    "ResidualBlocks": ":class:`piazzi.ResidualBlocks`",
    "BenchmarkProblem": ":class:`piazzi.benchmark.BenchmarkProblem`",
    "OptimizeResult": ":class:`piazzi.OptimizeResult`",
    "BatchedOptimizeResult": ":class:`piazzi.BatchedOptimizeResult`",
    "tuple of Tensor": ":class:`tuple` of :class:`torch.Tensor`",
    "tuple of str": ":class:`tuple` of :class:`str`",
    "LinearSolver": ":data:`piazzi.LinearSolver`",
    "ModelPreconditioner": ":class:`piazzi.ModelPreconditioner`",
    "torch.dtype": ":class:`torch.dtype`",
    "torch.device": ":class:`torch.device`",
    "array_like": ":term:`numpy:array_like`",
    "sequence": ":term:`python:sequence`",
    "numpy.ndarray": ":class:`numpy.ndarray`",
    "scipy.optimize.Bounds": ":class:`scipy.optimize.Bounds`",
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "torch": ("https://docs.pytorch.org/docs/stable", None),
}

# -- HTML -----------------------------------------------------------------------------
# The GitHub mark (Octicons "mark-github", MIT licence), for the footer icon.
_GITHUB_MARK = (
    '<svg stroke="currentColor" fill="currentColor" stroke-width="0" viewBox="0 0 16 16">'
    '<path fill-rule="evenodd" d="'
    "M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.4"
    "9-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.5"
    "8 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.3"
    "1-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36."
    "09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.8"
    "7 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013"
    " 0 0 0 16 8c0-4.42-3.58-8-8-8z"
    '"></path></svg>'
)

html_theme = "furo"
html_title = f"piazzi {release}"
html_static_path = ["_static", "../src/piazzi/benchmark/_assets"]  # report.js and report.css
html_css_files = ["tables.css"]  # alternating rows in tables, including notebook outputs
# api.html redirects old links (the API reference moved to api/).
html_extra_path = ["_extra"]
html_theme_options = {
    "source_repository": "https://github.com/cai4cai/torch-piazzi",
    "source_branch": "main",
    "source_directory": "docs/",
    # A GitHub icon in the footer of every page, next to the sidebar's "Project links".
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/cai4cai/torch-piazzi",
            "html": _GITHUB_MARK,
            "class": "",
        },
    ],
}
copybutton_prompt_text = r">>> |\.\.\. |\$ "
copybutton_prompt_is_regexp = True
