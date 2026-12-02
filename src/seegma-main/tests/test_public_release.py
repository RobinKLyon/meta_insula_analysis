"""release/make_public.py, on a throwaway repository: the snapshot leaves out the private files and
the lab-only blocks, replaces the private addresses, stops on what must not go public (printed
masked when it is a code), and commits each release as one commit of the public clone, with no
history of the private one. And release/public.toml itself: it loads, and what it names exists."""
import importlib.util
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "release" / "make_public.py"

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _module():
    spec = importlib.util.spec_from_file_location("make_public", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(cwd, *args):
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.org",
           "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.org"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True,
                          text=True).stdout


CONFIG = """
exclude = ["release/", "docs/server.md"]
[overlay]
".gitlab-ci.yml" = "release/public-ci.yml"
[[replace]]
old = "https://private.example.org/lab/seegma"
new = "https://gitlab.com/seegma/seegma"
[[rule]]
name = "lab server"
level = "block"
pattern = '(?i)big-?volta'
[[rule]]
name = "subject code"
level = "block"
mask = true
pattern = '\\b(?:GRE|Gre)_\\d{4}_(?![Qq][Zz])[A-Za-z]{3,5}\\b'
[[rule]]
name = "mentions the lab"
level = "warn"
pattern = 'the lab'
"""


def _private(tmp_path, readme_extra="", version="0.4.0"):
    repo = tmp_path / "private"
    (repo / "docs").mkdir(parents=True)
    (repo / "release").mkdir()
    (repo / "library" / "seegma").mkdir(parents=True)
    (repo / "library" / "seegma" / "__init__.py").write_text(f'__version__ = "{version}"\n')
    (repo / "README.md").write_text(
        "# sEEGma\n\nClone https://private.example.org/lab/seegma.git, see docs/server.md.\n\n"
        "<!-- site:skip -->\n\nOn big-volta, use the shared install.\n\n<!-- /site:skip -->\n\n"
        "The synthetic GRE_2025_QZAa passes.\n" + readme_extra)
    (repo / "docs" / "server.md").write_text("big-volta has 32 cores\n")
    (repo / ".gitlab-ci.yml").write_text("private: {}\n")
    (repo / "release" / "public-ci.yml").write_text("pages: {}\n")
    (repo / "release" / "public.toml").write_text(CONFIG)
    _git(repo, "init", "-q")  # no -b: the git of the CI image predates it (2.28)
    _git(repo, "symbolic-ref", "HEAD", "refs/heads/dev")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "private history that must not go public")
    _git(repo, "tag", f"v{version}")
    return repo


def _make(mp, repo, tag, tmp_path, **kw):
    return mp.make(tag, config=repo / "release" / "public.toml", repo=repo, terms=tmp_path / "none.txt", **kw)


def test_the_snapshot_is_cleaned_and_passes(tmp_path, capsys):
    mp = _module()
    repo = _private(tmp_path)
    out = tmp_path / "tree"
    assert _make(mp, repo, "v0.4.0", tmp_path, out=out) == 0
    readme = (out / "README.md").read_text()
    assert "https://gitlab.com/seegma/seegma.git" in readme and "private.example.org" not in readme
    assert "big-volta" not in readme and "site:skip" not in readme
    assert not (out / "release").exists() and not (out / "docs" / "server.md").exists()
    assert (out / ".gitlab-ci.yml").read_text() == "pages: {}\n"
    printed = capsys.readouterr().out
    assert "names a private file" in printed  # the README still names docs/server.md
    assert "no blocking finding" in printed


def test_a_server_name_or_a_code_stops_the_release_and_a_code_is_printed_masked(tmp_path, capsys):
    mp = _module()
    repo = _private(tmp_path, readme_extra="Data copied to big-volta for GRE_2024_ABCd.\n")
    clone = tmp_path / "public"
    _git(tmp_path, "init", "-q", str(clone))
    assert _make(mp, repo, "v0.4.0", tmp_path, public_repo=clone) == 2
    printed = capsys.readouterr().out
    assert "BLOCK  lab server" in printed and "BLOCK  subject code" in printed
    assert "ABCd" not in printed and "AAA_9999_AAAa" in printed
    assert "nothing goes public" in printed
    assert [p.name for p in clone.iterdir()] == [".git"] and not mp._has_commits(clone)


def test_private_terms_are_searched_and_printed_masked(tmp_path, capsys):
    mp = _module()
    repo = _private(tmp_path, readme_extra="Recorded by Dupont.\n")
    terms = tmp_path / "terms.txt"
    terms.write_text("# real names and codes, never in git\ndupont\n")
    assert mp.make("v0.4.0", config=repo / "release" / "public.toml", repo=repo, terms=terms) == 1
    printed = capsys.readouterr().out
    assert "BLOCK  private term" in printed and "Dupont" not in printed and "Aaaaaa" in printed


def test_each_release_is_one_public_commit_without_the_private_history(tmp_path):
    mp = _module()
    repo = _private(tmp_path)
    clone = tmp_path / "public"
    _git(tmp_path, "init", "-q", str(clone))
    _git(clone, "config", "user.name", "t")
    _git(clone, "config", "user.email", "t@example.org")
    assert _make(mp, repo, "v0.4.0", tmp_path, public_repo=clone) == 0
    # a second release: a file removed in private disappears from the public tree
    (repo / "docs" / "guide.md").write_text("a guide\n")
    (repo / "library" / "seegma" / "__init__.py").write_text('__version__ = "0.5.0"\n')
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "more private history")
    _git(repo, "tag", "v0.5.0")
    assert _make(mp, repo, "v0.5.0", tmp_path, public_repo=clone) == 0
    log = _git(clone, "log", "--format=%s", "main")
    assert log.split("\n")[:2] == ["sEEGma 0.5.0", "sEEGma 0.4.0"] and "private" not in log
    assert _git(clone, "tag").split() == ["v0.4.0", "v0.5.0"]
    assert (clone / "docs" / "guide.md").exists() and not (clone / "release").exists()
    # the same tag twice, or a tag that is not v<version>, is refused
    with pytest.raises(mp.Blocked, match="already has the tag"):
        _make(mp, repo, "v0.5.0", tmp_path, public_repo=clone)
    _git(repo, "tag", "release-x")
    assert _make(mp, repo, "release-x", tmp_path, public_repo=clone) == 1


def test_the_real_configuration_loads_and_names_what_exists():
    mp = _module()
    cfg = mp.load_config()
    for public, source in cfg["overlay"].items():
        assert (ROOT / source).is_file(), source
    for path in cfg["exclude"]:
        assert (ROOT / path.rstrip("/")).exists(), f"release/public.toml excludes {path}, which is gone"
    assert {r["level"] for r in cfg["rule"]} <= {"block", "warn"}
    code = next(r for r in cfg["rule"] if r["name"] == "subject code")["regex"]
    assert not code.search("GRE_2025_QZAa ans912 ans000") and code.search("ans123")


def test_the_redirect_of_the_root_address_points_to_the_public_site():
    """release/root-site (the project seegma.gitlab.io) sends its root and every other path to the
    address public.toml gives the website."""
    mp = _module()
    site = next(r["new"] for r in mp.load_config()["replace"] if "gitlab.io" in r["new"])
    host, path = site.split("://")[1].split("/", 1)
    path = "/" + path
    root = ROOT / "release" / "root-site"
    assert host == "seegma.gitlab.io" and path == "/seegma/"
    rules = [line.split() for line in (root / "public" / "_redirects").read_text().split("\n")
             if line.strip() and not line.startswith("#")]
    # the site's own path first (shown, not redirected: a loop while it is unpublished), then the rest
    assert rules[0][0] == f"{path}*" and rules[0][2] == "200" and (root / "public" / rules[0][1].lstrip("/")).is_file()
    assert rules[-1] == ["/*", f"{path}:splat", "301"]
    index = (root / "public" / "index.html").read_text()
    assert f'url={path}"' in index and f'href="{site}"' in index
