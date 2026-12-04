"""Sphinx configuration for the torchalg documentation."""

project = "torchalg"
extensions = [
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "myst_parser",
]
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}
# Local-only notes are gitignored (the cost pages and dependency-architecture.md are the
# tracked ones), so a CI checkout never has them: exclude them to build the same set here.
exclude_patterns = [
    "_build",
    "bamg",
    "bootcmatch",
    "requests",
    "plan.md",
    "review-ready-plan.md",
    "rust-native.md",
    "future-algorithmic-changes.md",
    "implementations/[!c]*.md",
    "api/_autosummary/*.tmp",
]
html_theme = "furo"

autosummary_generate = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False
napoleon_use_ivar = True  # Attributes: sections would duplicate dataclass field entries
# "Cost:" docstring sections render like Notes.
napoleon_custom_sections = [("Cost", "notes_style")]
myst_enable_extensions = ["dollarmath", "amsmath"]
templates_path = ["_templates"]
