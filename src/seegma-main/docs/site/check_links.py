"""After `quarto render`: check every link of the built site, and exit with status 1 if one is broken.

    cd docs && python site/check_links.py        # checks _site/

Checked: a link to a page, image or file of the site points to a file that exists, and its #anchor
to an id on that page; a link to a file or folder of the repository (as site/links.lua writes them)
points to one git tracks in this checkout, which is what main holds once this branch is merged.
Links to other sites are not followed. Standard library only.
"""
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

DOCS = Path(__file__).resolve().parents[1]
SITE = DOCS / "_site"
REPO = "https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma/-/"
COPIES = {"tutorial_report.html"}  # pages copied as they are (site/post_render.py), not checked
# the path the site is served under (website: site-url: of _quarto.yml), e.g. /seegma/
BASE = urlsplit(re.search(r"^\s*site-url:\s*(\S+)", (DOCS / "_quarto.yml").read_text(), re.M).group(1)).path


class Page(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.links, self.ids = [], set()
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if attrs.get("id"):
            self.ids.add(attrs["id"])
        url = attrs.get("href") if tag in ("a", "link") else attrs.get("src") if tag in ("img", "script") else None
        if url:
            self.links.append(url)


def tracked():
    """The files git tracks, and every folder above them, as paths from the root of the repository;
    without git (an image that lacks it, a copy made by git archive), the files of the checkout."""
    root = DOCS.parent
    try:
        out = subprocess.run(["git", "-C", str(root), "ls-files"], capture_output=True, text=True,
                             check=True).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError):
        print("git ls-files failed: the links to the repository are checked against the files of the folder")
        out = [str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()]
    files = {f for f in out if f}
    folders = {str(p) for f in files for p in Path(f).parents if str(p) != "."}
    return files, folders


def problems(site=SITE):
    pages = {f: Page(f.read_text(errors="replace")) for f in site.rglob("*.html")
             if "site_libs" not in f.parts and f.name not in COPIES}
    files, folders = tracked()
    found = []
    for f, page in sorted(pages.items()):
        for url in page.links:
            parts = urlsplit(url)
            if url.startswith(REPO):
                m = re.match(r"(blob|tree|raw)/[^/]+/([^#?]*)", url[len(REPO):])
                path = unquote(m.group(2)).rstrip("/") if m else ""
                if m and path not in (folders if m.group(1) == "tree" else files):
                    found.append((f, url, "not in the repository"))
                continue
            if parts.scheme or url.startswith("//"):
                continue
            if parts.path.startswith(BASE):  # from the root of the server (404.html), under site-url
                target = (site / unquote(parts.path[len(BASE):])).resolve()
            else:
                target = (f.parent / unquote(parts.path)).resolve() if parts.path else f
            if target.is_dir():
                target = target / "index.html"
            if not target.exists():
                found.append((f, url, "no such file"))
            elif parts.fragment and target in pages and unquote(parts.fragment) not in pages[target].ids:
                found.append((f, url, "no such anchor"))
    return len(pages), found


if __name__ == "__main__":
    n, found = problems()
    for f, url, why in found:
        print(f"{f.relative_to(SITE)}: {url} ({why})")
    print(f"{n} pages, {len(found)} broken links")
    sys.exit(1 if found else 0)
