#!/usr/bin/env python3
"""Render every Mermaid block in README.md and docs/ and fail on any error.

    python3 scripts/demo/check_mermaid.py [--shots DIR] [--version 11.17.2]

Installs that Mermaid release into a temporary directory with npm, renders each
block in headless Chromium and removes the directory. Nothing is added to the
project. ``--shots`` also saves a picture of each diagram, light and dark.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BLOCK = re.compile(r"^```mermaid[ \t]*\n(.*?)^```[ \t]*$", re.M | re.S)
# Anything that looks like the start of a diagram, however it is fenced.
OPENING = re.compile(r"^[ \t]*(?:`{3,}|~{3,})[ \t]*mermaid\b", re.M)
RENDER = """async ([code, theme]) => {
  mermaid.initialize({startOnLoad: false, theme, securityLevel: 'strict'});
  document.body.style.background = theme === 'dark' ? '#0d1117' : '#ffffff';
  try {
    await mermaid.parse(code);
    const {svg} = await mermaid.render('d' + Math.floor(Math.random() * 1e9), code);
    document.body.innerHTML = '<div id="out" style="width:880px;padding:12px">' + svg + '</div>';
    return /Syntax error/i.test(document.body.textContent) ? 'syntax error in rendering' : '';
  } catch (e) { return String(e.message || e); }
}"""


def find_blocks(text: str) -> tuple[list[tuple[int, str]], int]:
    """Return (line, code) for each diagram, and how many openings went unread."""
    blocks = [(text[:m.start()].count("\n") + 1, m.group(1)) for m in BLOCK.finditer(text)]
    return blocks, len(OPENING.findall(text)) - len(blocks)


def main() -> int:
    from playwright.sync_api import sync_playwright

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--version", default="11.17.2", help="Mermaid release to test against")
    parser.add_argument("--shots", type=Path)
    args = parser.parse_args()

    blocks, unread = [], 0
    for path in [REPO / "README.md", *sorted((REPO / "docs").rglob("*.md"))]:
        found, missed = find_blocks(path.read_text())
        blocks += [(f"{path.relative_to(REPO)}:{line}", code) for line, code in found]
        if missed:
            unread += missed
            print(f"FAIL  {path.relative_to(REPO)}: {missed} mermaid block(s) not fenced as ```mermaid ... ```")
    if not blocks:
        print("no mermaid blocks found")
        return 1

    failures = 0
    with tempfile.TemporaryDirectory(prefix="nf-mermaid-") as work:
        subprocess.run(["npm", "install", "--prefix", work, "--no-audit", "--no-fund", "--ignore-scripts",
                        f"mermaid@{args.version}"], check=True, capture_output=True, timeout=600)
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch()
            page = browser.new_page(viewport={"width": 1400, "height": 1000})
            page.set_content("<!doctype html><body></body>")
            page.add_script_tag(path=f"{work}/node_modules/mermaid/dist/mermaid.min.js")
            for number, (where, code) in enumerate(blocks, 1):
                kind = code.split(None, 1)[0]
                error = ""
                for theme in ("default", "dark"):
                    error = page.evaluate(RENDER, [code, theme])
                    if error:
                        break
                    if args.shots:
                        args.shots.mkdir(parents=True, exist_ok=True)
                        page.locator("#out").screenshot(path=str(args.shots / f"{number:02d}-{theme}.png"))
                failures += bool(error)
                print(f"{'FAIL' if error else 'ok  '}  {where}  {kind}" + (f"\n      {error}" if error else ""))
            browser.close()
    print(f"{len(blocks) - failures}/{len(blocks)} diagrams render with Mermaid {args.version}")
    return 1 if failures or unread else 0


if __name__ == "__main__":
    sys.exit(main())
