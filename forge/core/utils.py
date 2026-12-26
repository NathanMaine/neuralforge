"""Shared utility functions."""
import hashlib
import json
import os
import re
from datetime import datetime
from pathlib import Path


def slugify(text: str) -> str:
    """Convert text to a URL-friendly slug.

    Lowercases, strips non-alphanumeric characters (except hyphens),
    collapses consecutive hyphens, and trims leading/trailing hyphens.
    """
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_]+", "-", text)
    text = re.sub(r"-+", "-", text)
    text = text.strip("-")
    return text


def content_hash(text: str) -> str:
    """Return the MD5 hex digest of the given text."""
    return hashlib.md5(text.encode("utf-8")).hexdigest()


# A URL's password and any query string, where a private feed carries its token.
# Neither pattern may look for "http://" first: that takes quadratic time on a
# long value, which anyone who names a source or serves a sitemap controls.
_URL_USERINFO = re.compile(r"(?<=://)[^/\s?#]*@")
_URL_QUERY = re.compile(r"\?[^\s#]+")


def redact_url_secrets(text: str) -> str:
    """*text* for a log, without the passwords and query strings of its URLs."""
    return _URL_QUERY.sub("?<redacted>", _URL_USERINFO.sub("<redacted>@", text))


def write_json(path: Path, data) -> None:
    """Write *data* to *path* whole, so an interrupted save leaves the old file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    with open(temporary, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)


def now_iso() -> str:
    """Return the current datetime as an ISO 8601 string."""
    return datetime.now().isoformat()
