from ..BaseClassificationSystem import HierarchicalClassificationSystem
from ..registry import register
import re


@register("ICATUS")
class ClassificationSystemICATUS(HierarchicalClassificationSystem):
    """
    Classification system for ICATUS 2016, registered under "ICATUS".

    ICATUS codes are plain digit strings whose length is their level, so each additional
    digit descends one level: `1` above `11` above `111`.
    """

    def get_root_categories(self) -> list[dict]:
        """
        Return the first level of the hierarchy.

        Returns:
            list[dict]: one `code`/`description` dict per single-digit major division.
        """
        return [
            {"code": c.code, "description": c.description}
            for c in self.codes
            if len(c.code) == 1
        ]

    def get_prefixes(self, code: str) -> list[str]:
        """
        Return the prefixes of a ICATUS code, broadest first.

        One prefix per leading digit, since a code's length is its level.

        Parameters:
            code (str): a ICATUS code.

        Returns:
            list[str]: the code's prefixes, ending with the code itself.
        """
        return [code[:i] for i in range(1, len(code) + 1)]


@register("COICOP")
class ClassificationSystemCOICOP(HierarchicalClassificationSystem):
    """
    Classification system for COICOP 2018, registered under "COICOP".

    COICOP codes are dot-separated groups of digits and the number of groups is the level,
    so `01` sits above `01.1`, which sits above `01.1.1`.
    """

    def get_root_categories(self) -> list[dict]:
        """
        Return the first level of the hierarchy.

        Returns:
            list[dict]: one `code`/`description` dict per two-digit division.
        """
        return [
            {"code": c.code, "description": c.description}
            for c in self.codes
            if len(c.code) == 2
        ]

    def get_prefixes(self, code: str) -> list[str]:
        """
        Return the prefixes of a COICOP code, broadest first.

        The code is split on the dot and rejoined one group at a time, so the separator is
        preserved in every prefix.

        Parameters:
            code (str): a COICOP code.

        Returns:
            list[str]: the code's prefixes, ending with the code itself.
        """
        codes = code.split(".")
        return [".".join(codes[:i]) for i in range(1, len(codes) + 1)]


@register("SEA")
class ClassificationSystemSEA(HierarchicalClassificationSystem):
    """
    Classification system for the SEA 2021, registered under "SEA".

    SEA codes follow COICOP down to four digits and then continue after a space, so `01`
    sits above `0111`, which sits above `0111 100`. Spaces are stripped before the
    hierarchy is derived and re-inserted after the fourth digit.
    """

    def get_root_categories(self) -> list[dict]:
        """
        Return the first level of the hierarchy.

        Returns:
            list[dict]: one `code`/`description` dict per two-digit division.
        """
        return [
            {"code": c.code, "description": c.description}
            for c in self.codes
            if len(c.code) == 2
        ]

    def get_prefixes(self, code: str) -> list[str]:
        """
        Return the prefixes of a SEA code, broadest first.

        Spaces are removed first; prefixes up to four digits are cut directly, and longer ones
        get a space re-inserted after the fourth digit, which is the notation the published
        SEA uses.

        Parameters:
            code (str): a SEA code.

        Returns:
            list[str]: the code's prefixes, ending with the code itself.
        """
        code = code.replace(" ", "")
        prefixes = []
        for i in range(2, len(code) + 1):
            if i <= 4:
                prefixes.append(code[:i])
            else:
                prefixes.append(code[:4] + " " + code[4:i])
        return prefixes
