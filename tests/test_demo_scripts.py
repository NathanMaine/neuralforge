"""The demo's privacy check must fail when it cannot look, and the demo must clean up."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "demo"))

import check_mermaid  # noqa: E402
import leakcheck  # noqa: E402

# Planted values are put together here so that this file does not match itself.
PRIVATE_IP = ".".join(["10", "20", "30", "40"])
TOOLS = shutil.which("tesseract") and shutil.which("ffmpeg")


def _email(domain: str) -> str:
    return "jane" + "@" + domain


@pytest.mark.parametrize("domain", ["test-corp.com", "example-bank.co.uk", "test.io", "corp.com"])
def test_an_address_that_only_looks_reserved_is_reported(domain):
    assert "real email address" in leakcheck.find(f"write to {_email(domain)}.", {})


@pytest.mark.parametrize("domain", ["example.com", "acme.example", "lab.test", "nowhere.invalid"])
def test_a_reserved_address_is_allowed(domain):
    assert leakcheck.find(f"write to {_email(domain)}.", {}) == []


@pytest.mark.parametrize("value", [
    "github_" + "pat_" + "A1" * 20,
    ".".join(["100", "101", "102", "103"]),
    "fd7a:" + "115c:a1e0::1",
])
def test_more_private_shapes_are_reported(value):
    assert leakcheck.find(f"host {value} end", {})


def test_env_secrets_are_read_past_comments_and_other_key_names(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text(
        "API_KEY=abcdefgh12345678  # rotate monthly\n"
        "export DB_PASS='hunter2hunter2'\n"
        "PORT=8090\n")
    monkeypatch.setattr(leakcheck, "REPO", tmp_path)

    terms = leakcheck.local_terms()

    assert "local .env value" in leakcheck.find("saw abcdefgh12345678 here", terms)
    assert "local .env value" in leakcheck.find("saw hunter2hunter2 here", terms)


def test_the_user_name_is_searched_for_without_a_user_variable(monkeypatch):
    monkeypatch.delenv("USER", raising=False)
    monkeypatch.delenv("USERNAME", raising=False)

    assert leakcheck.local_terms()["user name"]


@pytest.mark.parametrize("command", [
    ["no-such-tool-for-this-test"],
    [sys.executable, "-c", "raise SystemExit(3)"],
])
def test_a_tool_that_cannot_run_or_fails_is_an_error(command):
    with pytest.raises(leakcheck.ScanError):
        leakcheck._run(*command)


def test_a_missing_reader_is_not_a_clean_result(tmp_path, monkeypatch):
    pytest.importorskip("PIL")  # not an app requirement
    from PIL import Image

    shot = tmp_path / "shot.png"
    Image.new("RGB", (40, 40)).save(shot)
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(leakcheck.ScanError):
        leakcheck.scan_media([shot], {})


@pytest.mark.skipif(not TOOLS, reason="needs tesseract and ffmpeg")
def test_text_shown_in_a_gif_is_read(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image, ImageDraw, ImageFont

    frames = []
    for text in ("nothing here", f"host {PRIVATE_IP}"):
        frame = Image.new("RGB", (900, 200), "white")
        ImageDraw.Draw(frame).text((40, 60), text, fill="black", font=ImageFont.load_default(size=64))
        frames.append(frame)
    clip = tmp_path / "clip.gif"
    frames[0].save(clip, save_all=True, append_images=frames[1:], duration=1500, loop=0)

    problems, counts = leakcheck.scan_media([clip], {})

    assert any("private network address" in p for p in problems), problems
    assert counts["frames read by OCR"] >= 2


@pytest.mark.skipif(not TOOLS, reason="needs tesseract and ffmpeg")
def test_picture_metadata_is_read(tmp_path):
    pytest.importorskip("PIL")
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("Comment", f"built on {PRIVATE_IP}", zip=True)
    shot = tmp_path / "shot.png"
    Image.new("RGB", (40, 40)).save(shot, pnginfo=info)

    problems, _ = leakcheck.scan_media([shot], {})

    assert any("private network address" in p for p in problems), problems


def _png_chunk(kind: bytes, data: bytes) -> bytes:
    return len(data).to_bytes(4, "big") + kind + data + bytes(4)


def _box(kind: bytes, data: bytes) -> bytes:
    return (8 + len(data)).to_bytes(4, "big") + kind + data


def _container(kind: str, pixels: bytes, note: bytes) -> bytes:
    """A skeleton file with *pixels* where compressed data goes and *note* beside it."""
    if kind == ".png":
        return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"tEXt", note) + _png_chunk(b"IDAT", pixels)
    if kind == ".gif":
        comment = b"!\xfe" + bytes([len(note)]) + note + b"\x00"
        image = b"," + bytes(9) + b"\x08" + bytes([len(pixels)]) + pixels + b"\x00"
        return b"GIF89a" + bytes(7) + comment + image + b";"
    if kind == ".jpg":
        return b"\xff\xd8\xff\xfe" + (len(note) + 2).to_bytes(2, "big") + note + b"\xff\xda" + pixels
    return _box(b"ftyp", b"isom") + _box(b"mdat", pixels) + _box(b"moov", note)


@pytest.mark.parametrize("kind", [".png", ".gif", ".jpg", ".mp4"])
def test_patterns_are_not_searched_for_inside_compressed_pixels(kind):
    # Megabytes of compressed data hold something email shaped about one time in seven.
    pixels, note = _email("by-chance.org").encode(), f"built on {PRIVATE_IP}".encode()

    kept = leakcheck._beside_pixels(kind, _container(kind, pixels, note))

    assert pixels not in kept
    assert note in kept


@pytest.mark.parametrize("data", [b"\x00\x00\x00\x02moov", b"GIF89a" + bytes(7) + b"?"])
def test_a_file_that_cannot_be_taken_apart_is_an_error(data):
    with pytest.raises(leakcheck.ScanError):
        leakcheck._beside_pixels(".gif" if data.startswith(b"GIF") else ".mp4", data)


@pytest.mark.parametrize("text", [
    "```mermaid \nflowchart TD\n  A-->B\n``` \n",
    "  ```mermaid\n  flowchart TD\n  ```\n",
    "~~~mermaid\nflowchart TD\n~~~\n",
    "```mermaid\nflowchart TD\n",
])
def test_no_diagram_is_skipped_without_a_word(text):
    blocks, missed = check_mermaid.find_blocks(text)

    assert len(blocks) + missed == 1
    assert missed or "flowchart" in blocks[0][1]


def test_a_start_that_fails_removes_what_it_started(tmp_path, monkeypatch):
    for module in ("playwright", "httpx"):
        pytest.importorskip(module)
    import run_demo_capture

    commands = []

    def run(command, *args, **kwargs):
        commands.append(command)
        return subprocess.CompletedProcess(command, 0, b"", b"")

    def never_ready(*args):
        raise SystemExit("Qdrant did not become ready")

    monkeypatch.setattr(run_demo_capture.subprocess, "run", run)
    monkeypatch.setattr(run_demo_capture, "wait_for", never_ready)

    with pytest.raises(SystemExit):
        with run_demo_capture.Stack(None, tmp_path):
            raise AssertionError("must not get this far")

    started = [c[c.index("--name") + 1] for c in commands if c[:2] == ["docker", "run"]]
    removed = [c[-1] for c in commands if c[:2] == ["docker", "rm"]]
    assert len(started) == 2 and removed == started
