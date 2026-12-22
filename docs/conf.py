from pathlib import Path
import re

project = "RFMSU"

author = "Miguel García-Torres and Thomas Vanhaeren"

copyright = "2026, RFMSU contributors"

# Obtain the version directly from the package source.
package_init = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "rfmsu"
    / "__init__.py"
)

source = package_init.read_text(encoding="utf-8")

release = re.search(
    r'^__version__\s*=\s*["\']([^"\']+)["\']',
    source,
    re.MULTILINE,
).group(1)

version = release

extensions = [
    "myst_parser",
    "sphinx_gallery.gen_gallery",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}

root_doc = "index"

language = "en"

exclude_patterns = [
    "_build",
    "Thumbs.db",
    ".DS_Store",
]

myst_heading_anchors = 3

myst_enable_extensions = [
    "colon_fence",
    "dollarmath",
    "deflist",
]

html_theme = "furo"

html_title = "RFMSU Documentation"


# Automatically generated example gallery.
sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"[\\/][0-9]{2}_.+\.py$",
    "within_subsection_order": "FileNameSortKey",
    "plot_gallery": True,
    "abort_on_example_error": True,
    "run_stale_examples": True,
    "ignore_pattern": r"(__init__\.py|benchmark_real_high_dimensional_data\.py)$",
}
