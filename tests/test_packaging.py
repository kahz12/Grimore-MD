"""Every package under grimore/ is a regular package.

pyproject.toml sets ``namespaces = false``, so setuptools leaves any folder
without an ``__init__.py`` out of the wheel. Editable installs (CI, a dev
checkout) still import such folders as namespace packages, so nothing else
notices: a ``pip install .`` once shipped without cognition, memory, ingest,
utils and output.
"""
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent.parent / "grimore"


def test_every_folder_with_python_code_has_an_init():
    missing = [
        str(folder.relative_to(PACKAGE_ROOT.parent))
        for folder in [PACKAGE_ROOT, *PACKAGE_ROOT.rglob("*")]
        if folder.is_dir()
        and folder.name != "__pycache__"
        and any(folder.glob("*.py"))
        and not (folder / "__init__.py").exists()
    ]
    assert missing == []
