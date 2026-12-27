"""The dashboard's files, as text. Titles and quotes in the clean-up come out of documents."""
import re
from pathlib import Path

_WEB = Path(__file__).resolve().parents[1] / "web"


def test_the_clean_up_never_turns_text_into_html():
    script = (_WEB / "cleanup.js").read_text()

    assert not re.search(
        r"innerHTML|outerHTML|insertAdjacentHTML|setHTML|document\.write|createContextualFragment"
        r"|DOMParser|srcdoc|\beval\b|new Function", script)


def test_every_part_of_the_page_that_the_clean_up_uses_is_there():
    used = set(re.findall(r'byId\("([^"]+)"\)', (_WEB / "cleanup.js").read_text()))
    there = re.findall(r'\bid="([^"]+)"', (_WEB / "index.html").read_text())

    assert used and used <= set(there)
    assert len(there) == len(set(there))
