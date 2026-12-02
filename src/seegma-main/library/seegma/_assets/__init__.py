"""What the pages sEEGma writes share: the wordmark (docs/img, copied here so that the installed
library carries it) and the style of a page."""
import os

__all__ = ["wordmark_svg", "PAGE_CSS"]

_HERE = os.path.dirname(os.path.abspath(__file__))


def wordmark_svg(height=34):
    """The sEEGma wordmark as inline SVG, `height` pixels high (its width follows)."""
    with open(os.path.join(_HERE, "seegma_wordmark_blue_light.svg"), encoding="utf-8") as f:
        svg = f.read()
    return svg.replace('width="1583" height="550"', f'height="{height}" role="img"', 1)


# The look shared by the report and the launcher: system font, one column of cards, quiet colours
PAGE_CSS = """
 :root { --ink: #1e2b38; --blue: #306998; --grey: #6b7887; --line: #e3e7eb; --bg: #f7f8fa; --card: #fff; --accent: #b2182b; }
 * { box-sizing: border-box; }
 body { margin: 0; font: 15px/1.5 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color: var(--ink); background: var(--bg); }
 header.top { display: flex; align-items: center; gap: 1.2em; padding: .9em 2em; background: var(--card); border-bottom: 1px solid var(--line); }
 header.top svg { flex: none; } header.top h1 { font-size: 1.25em; font-weight: 600; margin: 0; white-space: nowrap; } header.top .meta { color: var(--grey); font-size: .9em; margin-left: auto; }
 main { max-width: 1120px; margin: 0 auto; padding: 1.2em 2em 3em; }
 .card { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 1em 1.3em; margin: 0 0 1em; }
 .card h3 { margin: 0 0 .6em; font-size: 1em; font-weight: 600; color: var(--blue); }
 p.caption { color: var(--grey); font-size: .9em; margin: .4em 0 0; }
 .scroll { overflow-x: auto; }
 table.data { border-collapse: collapse; font-size: .9em; width: 100%; }
 table.data th, table.data td { padding: .3em .7em; border-bottom: 1px solid var(--line); text-align: left; white-space: nowrap; }
 table.data th { color: var(--grey); font-weight: 600; } table.data td.num, table.data th.num { text-align: right; font-variant-numeric: tabular-nums; }
 table.data tr.bold td { font-weight: 600; } table.data tbody tr:hover td { background: var(--bg); }
 button { font: inherit; padding: .4em 1em; border-radius: 6px; border: 1px solid #c3cad2; background: var(--card); color: var(--ink); cursor: pointer; }
 button.primary { background: var(--blue); color: #fff; border-color: var(--blue); } button.danger { color: var(--accent); border-color: var(--accent); }
 button:disabled { opacity: .45; cursor: default; }
 input[type=text], select { font: inherit; padding: .35em .5em; border: 1px solid #c3cad2; border-radius: 6px; background: var(--card); color: var(--ink); }
"""
