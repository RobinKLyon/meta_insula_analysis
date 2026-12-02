"""After `quarto render`: copy into _site/ the files the pages link to that live outside docs/."""
import os
import shutil
import sys
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]
OUT = DOCS / os.environ.get("QUARTO_PROJECT_OUTPUT_DIR", "_site")

# (file, the command that writes it: these files are not in git)
for src, dst, command in [("tutorial/tutorial_report.html", "tutorial_report.html",
                           "python tutorial/ex_stats.py")]:
    if not (DOCS.parent / src).exists():
        sys.exit(f"{src} is missing. Write it first, from the root of the repository: {command}")
    shutil.copyfile(DOCS.parent / src, OUT / dst)
