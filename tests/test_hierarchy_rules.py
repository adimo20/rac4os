"""get_prefixes of every built-in system, as pure functions (no data loaded).

These are the rules the whole hierarchy is derived from, so each code-format
quirk documented in the README gets a test here.
"""
import pytest

from rac4os.classification_system.registry import _REGISTRY_CS


def prefixes(system_id: str, code: str) -> list[str]:
    cls = _REGISTRY_CS[system_id]
    instance = object.__new__(cls)          # skip __init__: no file is loaded
    return instance.get_prefixes(code)


@pytest.mark.parametrize("system_id, code, expected", [
    # COICOP: dot-separated
    ("COICOP", "01.1.1.1", ["01", "01.1", "01.1.1", "01.1.1.1"]),
    ("COICOP", "01", ["01"]),
    ("ICATUS", "110", ["1", "11", "110"]),
    # SEA: space re-inserted after the 4th digit
    ("SEA", "0111 101", ["01", "011", "0111", "0111 1", "0111 10", "0111 101"]),
    ("SEA", "0111101", ["01", "011", "0111", "0111 1", "0111 10", "0111 101"]),
])
def test_get_prefixes(system_id, code, expected):
    assert prefixes(system_id, code) == expected



@pytest.mark.parametrize("system_id", ["COICOP", "ICATUS", "SEA"])
def test_root_codes_have_a_single_prefix(system_id):
    root = {"COICOP": "01", "ICATUS": "1", "SEA": "01"}[system_id]
    assert prefixes(system_id, root) == [root]
