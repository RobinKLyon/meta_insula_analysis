"""Write the API reference of the website (docs/reference/) with quartodoc.

One page per subpackage, listing what its __all__ exports (functions and classes; the constants
are left to their module), so that the reference follows the code without a list to keep in step.
The localisation has no __all__: its modules are listed one by one, with their public functions.
The docstrings are prose with doctest examples, rendered as they are; the renderer below only puts
the examples in code blocks, which Markdown would otherwise read as quotes (">>>").

    cd docs && python site/reference.py        # pip install -r site/requirements.txt first
"""
from pathlib import Path

import re

import griffe
from griffe import DocstringSectionParameters, DocstringSectionReturns, DocstringSectionText
from plum import dispatch
from quartodoc import Builder, MdRenderer

DOCS = Path(__file__).resolve().parents[1]
LIBRARY = DOCS.parent / "library"

# (title, modules): the order of the reference's sidebar
GROUPS = [
    ("Analysis", ["io", "preprocess", "spectral", "connectivity", "stats", "decoding", "rsa",
                  "fir", "spikes", "sleep", "viz", "report"]),
    ("Pipeline", ["chunking", "bids", "naming", "triggers", "log"]),
    ("Localisation", ["localisation.coreg", "localisation.detect", "localisation.shafts",
                      "localisation.naming", "localisation.freesurfer", "localisation.mni",
                      "localisation.labels", "localisation.anat_table", "localisation.qc",
                      "localisation.benchmark"]),
]


class SeegmaRenderer(MdRenderer):
    style = "seegma"

    @dispatch
    def render(self, el: DocstringSectionText):
        return fence_doctests(el.value)

    # seegma's numpydoc sections write "name : what it is" on one line, without a type: as a
    # definition list rather than quartodoc's table, whose Type column would hold the description
    @dispatch
    def render(self, el: DocstringSectionParameters):
        return definition_list(el.value, named=True)

    @dispatch
    def render(self, el: DocstringSectionReturns):
        return definition_list(el.value, named=False)


DOCTEST = re.compile(r"^\s*(>>>|\.\.\.)( |$)")
ROLE = re.compile(r":(?:func|meth|class|mod|attr|data|obj):`~?([^`]+)`")


def definition_list(items, named):
    out = []
    for item in items:
        text = " ".join(str(part).strip() for part in (item.annotation, item.description) if part)
        text = text.replace("\n", "\n    ") or " "
        out += [f"`{item.name}`" if named or item.name else "returns", f":   {text}", ""]
    return "\n".join(out)


def fence_doctests(text):
    """Each run of doctest lines, with the output that follows it up to a blank line, as a code block."""
    out, block = [], []
    for line in text.split("\n") + [""]:
        if DOCTEST.match(line) or (block and line.strip()):
            block.append(line)
            continue
        if block:
            out += ["```python", *block, "```"]
            block = []
        out.append(line)
    return "\n".join(out[:-1])


def documented_names(module):
    """What a module offers: its __all__ when it has one, else its public functions and classes."""
    names = module.exports if module.exports is not None else [
        name for name, member in module.members.items()
        if not name.startswith("_") and not member.is_alias]
    kept = []
    for name in names:
        name = name if isinstance(name, str) else name.name
        try:
            member = module[name]
            kind = member.final_target.kind if member.is_alias else member.kind
        except (KeyError, griffe.AliasResolutionError, griffe.CyclicAliasError):
            continue
        if kind in (griffe.Kind.FUNCTION, griffe.Kind.CLASS):
            kept.append(name)
    return kept


def summary(module):
    doc = module.docstring.value.strip() if module.docstring else ""
    return doc.split("\n\n")[0].replace("\n", " ") if doc else ""


def sections(package):
    out = []
    for group, modules in GROUPS:
        out.append({"title": group})
        for name in modules:
            module = package[name]
            out[-1].setdefault("contents", []).append({
                "kind": "page", "path": name.replace(".", "_"),
                "summary": {"name": f"seegma.{name}", "desc": summary(module)},
                "package": f"seegma.{name}", "contents": documented_names(module)})
    return out


def main():
    package = griffe.load("seegma", search_paths=[str(LIBRARY)], docstring_parser="numpy",
                          resolve_aliases=True, resolve_external=False)
    config = {
        "quartodoc": {
            "package": "seegma",
            "source_dir": str(LIBRARY),
            "dir": "reference",
            "title": "Reference",
            "sidebar": {"file": "reference/_sidebar.yml", "id": "reference", "title": "Reference"},
            "parser": "numpy",
            "renderer": {"style": "seegma",
                         "display_name": "relative"},
            "sections": sections(package),
        }
    }
    builder = Builder.from_quarto_config(config)
    builder.build()
    # Sphinx roles (:func:`x`) as plain code (`x`): the site has no Sphinx to resolve them; a link
    # to a section quartodoc did not write (it lists a class's properties without a section of
    # their own) as plain text; and a class on the page, for the styles of the reference alone
    # (site/style.scss)
    for page in (DOCS / "reference").glob("*.qmd"):
        text = ROLE.sub(r"`\1`", page.read_text())
        anchors = set(re.findall(r"\{ #([^ }]+) \}", text))
        text = re.sub(r"\[([^\]]+)\]\(#([^)]+)\)",
                      lambda m: m.group(0) if m.group(2) in anchors else m.group(1), text)
        page.write_text("---\nbody-classes: reference-page\n---\n\n" + text)


if __name__ == "__main__":
    import os
    os.chdir(DOCS)
    main()
