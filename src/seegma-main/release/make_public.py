"""Make the public snapshot of a release: one commit of the public repository per tag of this one.

    python release/make_public.py v0.4.0                         # check: what would go public, and what stops it
    python release/make_public.py v0.4.0 --out /tmp/public      # the same, and keep the cleaned tree
    python release/make_public.py v0.4.0 --public-repo ~/seegma-public            # commit and tag it there
    python release/make_public.py v0.4.0 --public-repo ~/seegma-public --push     # and push them

The tagged commit is exported (git archive: tracked files only, no history), then cleaned as
release/public.toml says: private files left out, the public CI file put in, lab-only Markdown
blocks (<!-- site:skip -->) dropped, the addresses of the private repository and preview replaced by
public ones. The cleaned tree is searched for what must not go public (lab servers and storage,
the private repository, subject codes, secrets, and the terms of the private terms file); one
blocking finding stops everything before the public repository is touched. Matches of the subject
codes, secrets and private terms are printed masked (letters as a, digits as 9).

With --public-repo, the tree replaces the content of that clone (a clone kept for releases only),
is committed as "sEEGma <version>" and tagged; the tag must be v<version> of the snapshot's
library/seegma/__init__.py. Nothing is pushed without --push. Standard library only, Python 3.11.
"""
import argparse
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import tomllib
from fnmatch import fnmatch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = Path(__file__).resolve().parent / "public.toml"
TERMS = Path(os.environ.get("SEEGMA_PRIVATE_TERMS", "~/.config/seegma/private_terms.txt")).expanduser()
SKIP_START = re.compile(r"^\s*<!--\s*site:skip\s*-->\s*$")
SKIP_END = re.compile(r"^\s*<!--\s*/site:skip\s*-->\s*$")
MARKDOWN = {".md", ".qmd"}
LARGE = 5_000_000  # bytes: a file above this is listed for a look


class Blocked(Exception):
    pass


def git(*args, cwd=ROOT, check=True):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if check and out.returncode:
        raise Blocked(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out


def mask(text):
    return re.sub(r"[A-Za-z]", lambda m: "A" if m.group().isupper() else "a", re.sub(r"\d", "9", text))


def load_config(path=CONFIG):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for rule in cfg.get("rule", []):
        rule["regex"] = re.compile(rule["pattern"])
        rule.setdefault("mask", False)
        if rule["level"] not in ("block", "warn"):
            raise ValueError(f"rule {rule['name']}: level is block or warn, not {rule['level']}")
    return cfg


def private_terms(path=TERMS):
    """The private terms, one per line ('#' starts a comment), as one masked blocking rule."""
    if not path or not Path(path).exists():
        return None
    terms = [t.strip() for t in Path(path).read_text(encoding="utf-8").split("\n")]
    terms = [t for t in terms if t and not t.startswith("#")]
    if not terms:
        return None
    alternatives = "|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True))
    return {"name": "private term", "level": "block", "mask": True,
            "regex": re.compile(rf"(?i)(?<![A-Za-z0-9])(?:{alternatives})(?![A-Za-z0-9])")}


def export(ref, dest, repo=ROOT):
    """The files of `ref` (tracked files only) into `dest`."""
    data = subprocess.run(["git", "archive", "--format=tar", ref], cwd=repo, capture_output=True)
    if data.returncode:
        raise Blocked(f"git archive {ref} failed: {data.stderr.decode().strip()}")
    with tarfile.open(fileobj=io.BytesIO(data.stdout)) as tar:
        tar.extractall(dest, filter="data")


def files_of(tree):
    return sorted(p for p in Path(tree).rglob("*") if p.is_file() or p.is_symlink())


def clean(tree, cfg):
    """Apply the overlays, exclusions, lab-only blocks and replacements of `cfg` to `tree`.
    Returns the notes worth printing (an excluded path absent from the tree...)."""
    tree, notes = Path(tree), []
    for public, source in cfg.get("overlay", {}).items():
        src = tree / source
        if not src.is_file():
            raise Blocked(f"overlay {public}: {source} is not in the snapshot")
        (tree / public).parent.mkdir(parents=True, exist_ok=True)
        data = src.read_bytes()
        (tree / public).write_bytes(data)
    for pattern in cfg.get("exclude", []):
        hits = [p for p in tree.rglob("*") if _excluded(p.relative_to(tree).as_posix(), pattern)]
        if not hits:
            notes.append(f"excluded path not in the snapshot: {pattern}")
        for p in sorted(hits, key=lambda p: len(p.parts)):
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p, ignore_errors=True)
            elif p.exists() or p.is_symlink():
                p.unlink()
    replacements = [(r["old"], r["new"]) for r in cfg.get("replace", [])]
    for path in files_of(tree):
        if path.is_symlink():
            continue
        text = _text(path)
        if text is None:
            continue
        new = drop_lab_blocks(text) if path.suffix in MARKDOWN else text
        for old, rep in replacements:
            new = new.replace(old, rep)
        if new != text:
            path.write_text(new, encoding="utf-8")
    return notes


def _excluded(rel, pattern):
    if pattern.endswith("/"):
        return rel == pattern[:-1] or fnmatch(rel, pattern[:-1])
    return fnmatch(rel, pattern)


def _text(path):
    try:
        return path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return None


def drop_lab_blocks(text):
    """`text` without its lines from <!-- site:skip --> to <!-- /site:skip -->, markers included."""
    out, skipping = [], False
    for line in text.split("\n"):
        if SKIP_START.match(line):
            skipping = True
        elif SKIP_END.match(line):
            skipping = False
        elif not skipping:
            out.append(line)
    return "\n".join(out)


def scan(tree, rules, excluded_files=()):
    """Findings in `tree`: (level, rule, path, line, shown text), the masked rules masked."""
    tree, findings = Path(tree), []
    named = [{"name": "names a private file", "level": "warn", "mask": False,
              "regex": re.compile(r"(?<![\w-])" + re.escape(Path(f).name) + r"(?![\w-])")}
             for f in excluded_files if not f.endswith("/")]
    for path in files_of(tree):
        rel = path.relative_to(tree).as_posix()
        if path.is_symlink():
            findings.append(("warn", "symbolic link", rel, 0, os.readlink(path)))
            continue
        data = path.read_bytes()
        if len(data) > LARGE:
            findings.append(("warn", "large file", rel, 0, f"{len(data) / 1e6:.1f} MB"))
        text = _text(path)
        lines = text.split("\n") if text is not None else [data.decode("latin-1")]
        for rule in [*rules, *named]:
            for i, line in enumerate(lines, 1):
                for m in rule["regex"].finditer(line):
                    shown = mask(m.group(0)) if rule["mask"] else m.group(0)
                    findings.append((rule["level"], rule["name"], rel, i if text is not None else 0, shown))
    return findings


def report(findings, notes, limit=5):
    blocking = [f for f in findings if f[0] == "block"]
    for note in notes:
        print(f"note   {note}")
    for level, name, rel, line, shown in blocking:
        print(f"BLOCK  {name:20s} {rel}:{line}  {shown}")
    warns = {}
    for f in findings:
        if f[0] == "warn":
            warns.setdefault(f[1], []).append(f)
    for name, items in warns.items():
        print(f"warn   {name}: {len(items)}")
        for _, _, rel, line, shown in items[:limit]:
            print(f"         {rel}:{line}  {shown}")
        if len(items) > limit:
            print(f"         ... {len(items) - limit} more (--all prints them)")
    return len(blocking)


def version_of(tree):
    text = (Path(tree) / "library" / "seegma" / "__init__.py").read_text(encoding="utf-8")
    return re.search(r"""__version__\s*=\s*["']([^"']+)["']""", text).group(1)


def commit(tree, clone, tag, version, branch="main", push=False):
    """Replace the content of `clone` by `tree`, commit it and tag it; push both if asked."""
    clone = Path(clone).expanduser().resolve()
    if not (clone / ".git").exists():
        raise Blocked(f"{clone} is not a git clone")
    if git("status", "--porcelain", cwd=clone).stdout.strip():
        raise Blocked(f"{clone} has changes of its own: keep a clone for releases only")
    if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}", cwd=clone, check=False).returncode == 0:
        raise Blocked(f"{clone} already has the tag {tag}")
    for entry in clone.iterdir():
        if entry.name == ".git":
            continue
        shutil.rmtree(entry) if entry.is_dir() and not entry.is_symlink() else entry.unlink()
    shutil.copytree(tree, clone, dirs_exist_ok=True, symlinks=True)
    if not _has_commits(clone):  # the first release: the branch is named before its first commit
        git("symbolic-ref", "HEAD", f"refs/heads/{branch}", cwd=clone)
    git("add", "--all", "--force", ".", cwd=clone)
    if not git("status", "--porcelain", cwd=clone).stdout.strip():
        raise Blocked(f"the snapshot of {tag} is identical to the last public commit")
    git("commit", "-q", "-m", f"sEEGma {version}", "-m", f"Release {tag}.", cwd=clone)
    git("tag", "-a", tag, "-m", f"sEEGma {version}", cwd=clone)
    print(f"committed and tagged {tag} in {clone}")
    if push:
        git("push", "origin", f"HEAD:refs/heads/{branch}", cwd=clone)
        git("push", "origin", f"refs/tags/{tag}", cwd=clone)
        print(f"pushed {branch} and {tag} to the origin of {clone}")


def _has_commits(clone):
    return git("rev-parse", "-q", "--verify", "HEAD", cwd=clone, check=False).returncode == 0


def make(ref, out=None, public_repo=None, push=False, terms=TERMS, config=CONFIG, repo=ROOT,
         show_all=False):
    """The whole release; returns the number of blocking findings (0: done)."""
    cfg = load_config(config)
    rules = list(cfg.get("rule", []))
    term_rule = private_terms(terms)
    if term_rule:
        rules.append(term_rule)
    else:
        print(f"note   no private terms file ({terms}): real subject codes are searched by pattern only")
    commit_id = git("rev-parse", "--verify", f"{ref}^{{commit}}", cwd=repo).stdout.strip()
    is_tag = git("rev-parse", "-q", "--verify", f"refs/tags/{ref}", cwd=repo, check=False).returncode == 0
    print(f"snapshot of {ref} ({commit_id[:8]}{', a tag' if is_tag else ', not a tag'})")
    work = Path(tempfile.mkdtemp(prefix="seegma-public-"))
    try:
        tree = work / "tree"
        export(ref, tree, repo)
        notes = clean(tree, cfg)
        findings = scan(tree, rules, cfg.get("exclude", []))
        version = version_of(tree)
        if public_repo and not is_tag:
            notes.append(f"{ref} is not a tag: a release is made from a tag")
        if public_repo and ref != f"v{version}":
            notes.append(f"the tag should be v{version}, the version of library/seegma/__init__.py")
        blocking = report(findings, notes, limit=10**9 if show_all else 5)
        n_files = len(files_of(tree))
        if out:
            out = Path(out).expanduser()
            if out.exists():
                shutil.rmtree(out)
            shutil.copytree(tree, out, symlinks=True)
            print(f"cleaned tree written to {out}")
        if blocking:
            print(f"{n_files} files, {blocking} blocking findings: nothing goes public")
            return blocking
        if public_repo and (not is_tag or ref != f"v{version}"):
            print("nothing goes public: release from the tag v<version>")
            return 1
        print(f"{n_files} files, version {version}, no blocking finding")
        if public_repo:
            commit(tree, public_repo, ref, version, push=push)
        return 0
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="release/make_public.py", description=__doc__.split("\n\n")[0])
    ap.add_argument("ref", help="the tag to release (any commit for a check)")
    ap.add_argument("--out", help="also write the cleaned tree to this folder (replaced if it exists)")
    ap.add_argument("--public-repo", help="clone of the public repository to commit the release into")
    ap.add_argument("--push", action="store_true", help="push the commit and the tag (with --public-repo)")
    ap.add_argument("--terms", default=str(TERMS),
                    help="private terms file, one term per line, never in git (default: %(default)s, "
                         "or $SEEGMA_PRIVATE_TERMS)")
    ap.add_argument("--all", action="store_true", help="print every warning, not the first five of each")
    a = ap.parse_args(argv)
    if a.push and not a.public_repo:
        ap.error("--push needs --public-repo")
    try:
        return 1 if make(a.ref, a.out, a.public_repo, a.push, Path(a.terms).expanduser(),
                         show_all=a.all) else 0
    except Blocked as e:
        print(f"stopped: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
