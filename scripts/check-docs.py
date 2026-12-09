#!/usr/bin/env python3
"""Check that relative Markdown links in the maintained documentation resolve."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
paths = [ROOT / name for name in ("README.md", "CONTRIBUTING.md", "SECURITY.md")]
for folder in ("docs", "crates", "examples", "benchmarks", "e2e"):
    paths.extend(p for p in (ROOT / folder).rglob("*.md")
                 if not any(part in ("target", "artifacts") for part in p.relative_to(ROOT).parts))
errors = []
for path in sorted(paths):
    for match in re.finditer(r"\[[^\]]*\]\(([^\s)]+)\)", path.read_text()):
        target = urlsplit(match.group(1).strip("<>"))
        if target.scheme or target.netloc or not target.path:
            continue
        resolved = path.parent / unquote(target.path)
        if not resolved.exists():
            line = path.read_text()[:match.start()].count("\n") + 1
            errors.append(f"{path.relative_to(ROOT)}:{line}: missing {target.path}")
if errors:
    raise SystemExit("\n".join(errors))
print(f"Checked local links in {len(paths)} Markdown files")
