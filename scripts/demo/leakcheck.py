#!/usr/bin/env python3
"""Fail if demo assets or docs hold anything private.

    python3 scripts/demo/leakcheck.py

The things to look for are collected in memory from this machine each time and
are never written out: user name, home and checkout paths, host names, the git
identity, secrets in local .env files, secret shapes, private network addresses
and real email addresses. The author credit already published on main is
allowed; a new mention is not.

Pictures are read with tesseract, and GIF and video frames are taken two a
second with ffmpeg. A tool that is missing or fails is an error, never "clean".
OCR is a second line of defence: it can misread, so the demo also checks the
page text before it records it.
"""
import getpass
import re
import shutil
import socket
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PICTURES = {".png", ".jpg", ".jpeg"}
CLIPS = {".gif", ".mp4", ".webm"}
MEDIA = PICTURES | CLIPS

SECRETS = {
    "API key": r"\bsk-[A-Za-z0-9_-]{20,}|\bnvapi-[A-Za-z0-9_-]{20,}|\bhf_[A-Za-z0-9]{24,}",
    "GitHub token": r"\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}",
    "AWS key": r"\bAKIA[0-9A-Z]{16}\b",
    "bearer or JWT": r"Bearer\s+[A-Za-z0-9._-]{24,}|\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.",
    "private key": r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    "private network address":
        r"\b(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
        r"\.\d{1,3}\.\d{1,3}\b|\b[fF][cCdD][0-9a-fA-F]{2}:[0-9a-fA-F]{0,4}:[0-9a-fA-F:]+",
}
# A reserved name counts only when the domain ends with it: test-corp.com is real.
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@(?!(?:[A-Za-z0-9-]+\.)*(?:example\.(?:com|net|org)|example|test|invalid)"
                   r"(?![A-Za-z0-9-]|\.[A-Za-z0-9]))"
                   r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASS|PWD|CRED|AUTH|DSN", re.I)


class ScanError(RuntimeError):
    """A check could not run, so nothing can be called clean."""


def _run(*command: str, timeout: int = 120) -> str:
    try:
        done = subprocess.run(command, cwd=REPO, capture_output=True, text=True,
                              errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ScanError(f"{Path(command[0]).name} did not run: {type(exc).__name__}") from exc
    if done.returncode:
        raise ScanError(f"{Path(command[0]).name} failed with exit {done.returncode}: "
                        f"{done.stderr.strip()[-200:]}")
    return done.stdout


def _optional(*command: str) -> str:
    """For what may not exist here: a macOS tool, an unset setting, a new file."""
    try:
        return _run(*command)
    except ScanError:
        return ""


def _secrets_in(env_file: Path) -> list[str]:
    values = []
    for line in env_file.read_text(errors="ignore").splitlines():
        key, sep, value = line.strip().removeprefix("export ").partition("=")
        value = value.strip()
        if value[:1] in ("'", '"'):
            value = value[1:].split(value[0])[0]
        else:
            value = re.split(r"\s+#", value)[0]
        secret = _SECRET_NAME.search(key) or re.search(r"://[^/\s:]+:[^/\s@]+@", value)
        if sep and len(value) >= 8 and secret:
            values.append(value)
    return values


def local_terms() -> dict[str, list[re.Pattern]]:
    """What identifies this machine and its owner, by category."""
    def literal(value: str) -> re.Pattern:
        return re.compile(re.escape(value), re.I)

    def word(value: str) -> re.Pattern:
        return re.compile(rf"(?<![A-Za-z0-9]){re.escape(value)}(?![A-Za-z0-9])", re.I)

    user = getpass.getuser()
    hosts = {socket.gethostname(), socket.gethostname().split(".")[0],
             _optional("scutil", "--get", "ComputerName").strip(),
             _optional("scutil", "--get", "LocalHostName").strip()}
    paths = [str(Path.home()), str(REPO.parent)]
    if REPO.parent.is_relative_to(Path.home()) and REPO.parent != Path.home():
        paths.append("~/" + REPO.parent.relative_to(Path.home()).as_posix())
    return {
        "user name": [word(user)] if len(user) > 2 else [],
        "home or checkout path": [literal(path) for path in paths],
        "host name": [word(h) for h in hosts if len(h) > 3 and h.lower() != "localhost"],
        "git identity": [literal(v) for v in (_optional("git", "config", "user.name").strip(),
                                              _optional("git", "config", "user.email").strip()) if v],
        "local .env value": [literal(value) for env_file in REPO.glob(".env*")
                             if env_file.name != ".env.example" for value in _secrets_in(env_file)],
    }


def _named(text: str, terms: dict[str, list[re.Pattern]], published: str = "") -> list[str]:
    """This machine's own values found in *text*, by category (never the values)."""
    found = []
    for category, patterns in terms.items():
        for pattern in patterns:
            matches = len(pattern.findall(text))
            # The author credit is allowed as often as it is already published.
            if category == "git identity":
                matches -= len(pattern.findall(published))
            if matches > 0:
                found.append(category)
    return found


def find(text: str, terms: dict[str, list[re.Pattern]], published: str = "") -> list[str]:
    """Categories of private data found in *text*."""
    found = _named(text, terms, published)
    found += [name for name, pattern in SECRETS.items() if re.search(pattern, text)]
    if EMAIL.search(text):
        found.append("real email address")
    return sorted(set(found))


def _runs(data: bytes) -> str:
    return "\n".join(run.decode("ascii") for run in re.findall(rb"[\x20-\x7e]{6,}", data))


def _beside_pixels(kind: str, data: bytes) -> bytes:
    """*data* without its compressed picture, where patterns match by chance.

    Everything else is kept: comments, tags, names and anything appended. A file
    that cannot be taken apart is an error, not an empty one.
    """
    def broken() -> ScanError:
        return ScanError(f"cannot take this {kind} apart to read what is beside the picture")

    kept = bytearray()
    if kind == ".png":
        at = 8
        while at + 8 <= len(data):
            end = at + 12 + int.from_bytes(data[at:at + 4], "big")
            if data[at + 4:at + 8] not in (b"IDAT", b"fdAT"):
                kept += data[at:end]
            at = end
        kept += data[at:]
    elif kind in (".jpg", ".jpeg"):
        start = data.find(b"\xff\xda")
        end = data.rfind(b"\xff\xd9")
        if start < 0:
            raise broken()
        kept += data[:start] + (data[end:] if end > start else b"")
    elif kind == ".gif":
        def blocks_end(at: int) -> int:
            while at < len(data) and data[at]:
                at += 1 + data[at]
            return at + 1

        if len(data) < 13:
            raise broken()
        at = 13 + (3 * 2 << (data[10] & 7) if data[10] & 0x80 else 0)
        kept += data[:at]
        while at < len(data) and data[at:at + 1] != b";":
            if data[at:at + 1] == b"!":
                end = blocks_end(at + 2)
                kept += data[at:end]
            elif data[at:at + 1] == b"," and at + 10 < len(data):
                table = 3 * 2 << (data[at + 9] & 7) if data[at + 9] & 0x80 else 0
                end = blocks_end(at + 11 + table)
            else:
                raise broken()
            at = end
        kept += data[at:]
    elif kind == ".mp4":
        at = 0
        while at + 8 <= len(data):
            size, header = int.from_bytes(data[at:at + 4], "big"), 8
            if size == 1:
                size, header = int.from_bytes(data[at + 8:at + 16], "big"), 16
            elif size == 0:
                size = len(data) - at
            if size < header:
                raise broken()
            if data[at + 4:at + 8] != b"mdat":
                kept += data[at:at + size]
            at += size
        kept += data[at:]
    else:
        kept += data
    return bytes(kept)


def _published(path: Path) -> str:
    """The file as it is on main, whose author credit is already public."""
    name = path.relative_to(REPO).as_posix()
    return _optional("git", "show", f"origin/main:{name}") or _optional("git", "show", f"main:{name}")


def _ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise ScanError("no ffmpeg, so GIF and video frames cannot be read") from exc
    return imageio_ffmpeg.get_ffmpeg_exe()


def _metadata(path: Path) -> str:
    """Text stored beside the pixels, including compressed PNG text."""
    try:
        from PIL import Image
    except ImportError as exc:
        raise ScanError("Pillow is needed to read picture metadata") from exc
    with Image.open(path) as image:
        values = [*image.info.items(), *image.getexif().items()]
    return "\n".join(f"{key} {value.decode('latin-1') if isinstance(value, bytes) else value}"
                     for key, value in values)


def scan_media(paths: list[Path], terms: dict) -> tuple[list[str], dict[str, int]]:
    """Read bytes, metadata and what is on screen in pictures, GIFs and videos."""
    problems: list[str] = []
    counts = {"media files": 0, "pictures read by OCR": 0, "frames read by OCR": 0}
    for path in paths:
        counts["media files"] += 1
        where = path.relative_to(REPO).as_posix() if path.is_relative_to(REPO) else path.name
        data, kind = path.read_bytes(), path.suffix.lower()
        # This machine's values are looked for everywhere; chance cannot produce them.
        problems += [f"{where}: {c}" for c in _named(_runs(data), terms)]
        problems += [f"{where}: {c}" for c in find(_runs(_beside_pixels(kind, data)), terms)]
        if kind in PICTURES or kind == ".gif":
            problems += [f"{where} (metadata): {c}" for c in find(_metadata(path), terms)]
        if kind in PICTURES:
            counts["pictures read by OCR"] += 1
            problems += [f"{where} (on screen): {c}" for c in find(_run("tesseract", str(path), "stdout"), terms)]
            continue
        with tempfile.TemporaryDirectory(prefix="nf-leak-") as work:
            _run(_ffmpeg(), "-loglevel", "error", "-i", str(path),
                 "-vf", "fps=2,mpdecimate", "-fps_mode", "vfr", f"{work}/%05d.png", timeout=600)
            frames = sorted(Path(work).glob("*.png"))
            if not frames:
                raise ScanError(f"no frames could be read from {where}")
            seen = "\n".join(_run("tesseract", str(frame), "stdout") for frame in frames)
            counts["frames read by OCR"] += len(frames)
        problems += [f"{where} (on screen): {c}" for c in find(seen, terms)]
    return sorted(set(problems)), counts


def scan(extra_texts: dict[str, str] | None = None) -> tuple[list[str], dict[str, int]]:
    """Return (problems, how many items of each kind were scanned)."""
    terms = local_terms()
    problems: list[str] = []

    def report(where: str, categories: list[str]) -> None:
        problems.extend(f"{where}: {category}" for category in categories)

    untracked = _run("git", "ls-files", "--others", "--exclude-standard", "-z").split("\0")
    files = {REPO / "README.md", *(REPO / "docs").rglob("*"), *(REPO / "scripts" / "demo").rglob("*"),
             *(REPO / name for name in untracked if name)}
    files = sorted(p for p in files if p.is_file() and "__pycache__" not in p.parts)
    media = [p for p in files if p.suffix.lower() in MEDIA]
    for path in files:
        if path not in media:
            report(path.relative_to(REPO).as_posix(),
                   find(path.read_bytes().decode("utf-8", "replace"), terms, _published(path)))
    found, counts = scan_media(media, terms)
    problems += found
    counts = {"text files": len(files) - len(media), **counts, "diff": 0, "transcripts": 0}

    diff = _run("git", "diff", "--no-color", "--no-ext-diff", "--no-textconv", "HEAD").splitlines()
    added = "\n".join(line[1:] for line in diff if line.startswith("+") and not line.startswith("+++"))
    removed = "\n".join(line[1:] for line in diff if line.startswith("-") and not line.startswith("---"))
    report("git diff (added lines)", find(added, terms, removed))
    counts["diff"] = 1

    for label, text in (extra_texts or {}).items():
        counts["transcripts"] += 1
        report(label, find(text, terms))
    return problems, counts


if __name__ == "__main__":
    try:
        problems, counts = scan()
    except ScanError as exc:
        sys.exit(f"NOT CHECKED: {exc}")
    terms = local_terms()
    print("scanned:", ", ".join(f"{n} {kind}" for kind, n in counts.items()))
    print("private data categories checked:",
          ", ".join([*(name for name, patterns in terms.items() if patterns), *SECRETS, "real email address"]))
    empty = [name for name, patterns in terms.items() if not patterns]
    if empty:
        print("nothing on this machine to search for:", ", ".join(empty))
    if problems:
        print("\n".join(f"LEAK {p}" for p in problems))
        sys.exit(1)
    print("clean")
