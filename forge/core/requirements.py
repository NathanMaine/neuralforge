"""What still requires an outdated edition, and which questions are about that."""
import re
from collections.abc import Iterable

from forge.config import LEVEL_2

# "CMMC Level 2", "levels 1 and 2", "level two", "L2" and "AC.L2-3.1.1". Not "Level 20", nor
# the levels of FIPS 140 ("security level 2", "FIPS 140-2 Level 2"), SP 800-63 (assurance)
# and the cloud guide (impact).
_ABOUT_LEVEL_2 = re.compile(
    r"(?<!140-[23] )(?<!assurance )(?<!impact )\b(?:"
    r"(?<!\bsecurity )(?:(?:levels?|lvl)[\s:-]*"
    r"(?:(?:1|one|i)\s*(?:and|or|to|through|vs\.?|versus|[&/\u2013-])\s*)?(?:2|two|ii)"
    r"|levels 1, ?2)|L-?2)\b",
    re.IGNORECASE,
)
_SAYS_LEVEL_2 = re.compile(r"(?:CMMC )?(?:2\.0 )?(?:level|lvl|L)[ :-]?(?:2|two|ii)", re.IGNORECASE)


def tidy(requirement: str) -> str:
    """*requirement* on one line, with CMMC Level 2 always written the same way."""
    requirement = " ".join(requirement.split())
    return LEVEL_2 if _SAYS_LEVEL_2.fullmatch(requirement) else requirement


def asked_about(question: str, requirements: Iterable[str]) -> set[str]:
    """Those of *requirements* that *question* is about.

    CMMC Level 2 is recognised in the forms people use. Any other has to be in the
    question word for word; capitals and spacing do not matter.
    """
    def named(requirement: str) -> bool:
        if requirement == LEVEL_2:
            return bool(_ABOUT_LEVEL_2.search(question))
        words = r"\s+".join(map(re.escape, requirement.split()))
        return bool(re.search(rf"(?<!\w){words}(?!\w)", question, re.IGNORECASE))

    return {requirement for requirement in requirements if named(requirement)}
