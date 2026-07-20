import subprocess
import sys
from importlib.resources import files
from pathlib import Path

import pytest

from python_package import normalize_name


def test_package_contains_py_typed_marker() -> None:
    assert files("python_package").joinpath("py.typed").is_file()


def test_package_imports_directly_from_source_tree(tmp_path: Path) -> None:
    source_root = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(source_root)!r})\n"
        "import python_package\n"
        "print(python_package.normalize_name('  Source   Tree '))\n"
    )

    completed = subprocess.run(
        [sys.executable, "-S", "-c", code],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "Source Tree"


def test_normalize_name_collapses_whitespace() -> None:
    assert normalize_name("  Ada   Lovelace  ") == "Ada Lovelace"


def test_normalize_name_preserves_single_words() -> None:
    assert normalize_name("Pixi") == "Pixi"


def test_normalize_name_rejects_empty_input() -> None:
    with pytest.raises(ValueError, match="value must contain text"):
        normalize_name(" \t ")
