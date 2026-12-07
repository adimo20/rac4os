"""Packaging promises: slim core install, bundled data, Python version."""

import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement

import pytest

from rac4os.classification_system.mapping import mapping

ROOT = Path(__file__).parent.parent


OPTIONAL = (
    "chromadb",
    "sentence_transformers",
    "ollama",
    "openai",
    "torch",
    "mistralai",
    "google.genai",
)


def test_version_is_a_string():
    import rac4os

    assert isinstance(rac4os.__version__, str)


def _loaded_optional_modules(statement: str) -> set[str]:
    """Run `statement` in a fresh interpreter and report which optional modules it loaded."""
    code = (
        f"{statement}\nimport sys\n"
        f"print(','.join(m for m in {OPTIONAL!r} if m in sys.modules))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=ROOT
    )
    assert result.returncode == 0, f"`{statement}` failed:\n{result.stderr}"
    out = result.stdout.strip().splitlines()
    return set(out[-1].split(",")) - {""} if out else set()


@pytest.mark.parametrize(
    "statement",
    [
        "import rac4os",
        "from rac4os.classification_system import get_classification_system",
        "from rac4os.agents.HierarchicalNavigation import HierarchicalNavigationAgent",
    ],
)
def test_core_imports_do_not_need_optional_extras(statement):
    """The core install has no chromadb/torch, so rac4os itself must not import them.

    dspy (via litellm) may import some of these on its own when they happen to be
    installed; that is not rac4os's doing, so whatever `import dspy` loads is subtracted.
    """
    from_dspy = _loaded_optional_modules("import dspy")
    added_by_rac4os = _loaded_optional_modules(statement) - from_dspy
    assert added_by_rac4os == set()


def _distributions(requirements) -> set[str]:
    """The distribution names in a requirement list, without version specifiers."""
    return {Requirement(r).name for r in requirements}


BACKEND_EXTRAS = ("local", "ollama", "openai", "huggingface", "mistral", "gemini")


def test_optional_extras_are_declared():
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    extras = pyproject["project"]["optional-dependencies"]
    assert set(BACKEND_EXTRAS) <= set(extras)
    for name in BACKEND_EXTRAS:
        assert "chromadb" in _distributions(extras[name]), (
            f"extra {name!r} must work on its own"
        )
    core = pyproject["project"]["dependencies"]
    assert not {"chromadb", "sentence-transformers", "torch"} & _distributions(core)


def test_every_dependency_has_a_lower_bound():
    """An unbounded `>=`-less requirement means version 0.0.1 is claimed to work.

    The dependency-floor CI job resolves to the oldest version each bound allows,
    so an unbounded requirement sends it back to a package's first ever release.
    """
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    unbounded = [
        r
        for group in [
            project["dependencies"],
            *project["optional-dependencies"].values(),
        ]
        for r in group
        if not any(
            s.operator in (">=", "==", "~=", ">") for s in Requirement(r).specifier
        )
    ]
    assert not unbounded, f"no lower bound declared for: {unbounded}"


def test_requires_python_matches_classifiers():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    minimum = project["requires-python"].removeprefix(">=")
    versions = [
        c.rsplit(" ", 1)[-1]
        for c in project["classifiers"]
        if c.startswith("Programming Language :: Python :: 3.")
    ]
    assert min(versions, key=lambda v: tuple(map(int, v.split(".")))) == minimum


@pytest.mark.parametrize("name", list(mapping))
def test_every_mapped_data_file_is_bundled(name):
    path = Path(mapping[name]["data_path"])
    assert path.exists(), f"{name}: {path} missing"
    assert path.suffix.lstrip(".") in {"txt", "json", "csv", "xml", "xlsx"}, (
        "file type must be listed in [tool.setuptools.package-data]"
    )


@pytest.mark.parametrize("name", list(mapping))
def test_mapping_entries_reference_registered_components(name):
    from rac4os.classification_system.registry import _REGISTRY_CS
    from rac4os.dataloaders.registry import _REGISTRY_DL

    entry = mapping[name]
    assert entry["classification_system"] in _REGISTRY_CS
    assert entry["loader_name"] in _REGISTRY_DL
    assert isinstance(entry["metadata"], dict)
