"""One HTML file per analysis: its tables and figures, to open anywhere and keep with the results.

Each method adds one card, under a section, for one kind of result the library produces:

``add_cluster``   a cluster test (:mod:`seegma.stats.cluster`): the channels x time image of the
                  statistic with the significant cells outlined, the table of the channels (the p
                  of their best cluster, the p corrected over time alone, the peak), and the time
                  course of each channel
``add_group``     the group test (:func:`seegma.stats.group_signflip`): its table, and one dot per
                  subject in each region with the estimate drawn bold beside the dots
``add_brain``     the channels on a glass brain (:func:`seegma.viz.brain_values_2d`; nilearn)
``add_table``     any table (sortable by a click on a column, cells that link elsewhere);
                  ``add_text`` a paragraph (the choices made: permutations, seed, correction);
                  ``add_pre`` text kept as written (a log); ``add_figure`` a matplotlib figure, or
                  several under a slider; ``add_image`` an image file, embedded

The page is self-contained (the figures are embedded), standard library and matplotlib only. With
plotly installed, the image, the time courses and the dots are interactive (hover gives the channel,
the time, the value and the p; a menu picks the channel; zoom); the file stays one HTML, plotly's
code included once (~4 MB). `interactive` chooses explicitly.

A report of the tutorial's cohort (tutorial/ex_stats.py writes one):

>>> import numpy as np
>>> from seegma.report import Report
>>> rng = np.random.default_rng(0)
>>> times = np.linspace(-0.2, 0.8, 101)
>>> tmap = rng.normal(0, 1, (4, 101)); tmap[1, 40:70] += 5
>>> p_map = np.where(np.abs(tmap) > 4, 0.01, 0.6)
>>> res = {"tmap": tmap, "p_fwe_map": p_map, "p_fwe": p_map.min(axis=1),
...        "p_fwe_time": np.array([0.5, 0.01, 0.7, 0.3]), "significant": p_map.min(axis=1) <= 0.05}
>>> report = Report("Detected against missed", interactive=False)
>>> report.add_cluster(res, times, ["A1-A2", "A2-A3", "A3-A4", "A4-A5"], "patient 0", timecourses=False)
>>> bool(report.channels(res, ["A1-A2", "A2-A3", "A3-A4", "A4-A5"], times).loc[1, "significant"])
True
"""
from __future__ import annotations

import base64
import html as _html
import importlib.util
import io
import itertools
import os
import time

import numpy as np
import pandas as pd

from ._assets import PAGE_CSS, wordmark_svg
from .version import code_version

__all__ = ["Report", "subject_means"]

# One neutral colour for the subjects' dots, a bold mark for the group (docs/analysis/figures.md)
DOT_COLOR = "0.45"
GROUP_COLOR = "#b2182b"
PLOTLY_DOT = "rgb(115,115,115)"
DPI = 110


def _plotly_available():
    return importlib.util.find_spec("plotly") is not None


def subject_means(df, groups="subject", roi="roi", effect="effect", weights=None):
    """One value per subject and region: the mean of the subject's channels in that region (weighted
    by the column `weights` when given, as :func:`seegma.stats.group_signflip` weights them).
    Columns `roi`, `subject`, `mean`, `n_channels`. A description of the data behind
    ``estimate_signflip``, not the statistic itself.

    >>> df = pd.DataFrame({"subject": list("aabb"), "roi": ["x"] * 4, "effect": [1., 3., 2., 2.]})
    >>> subject_means(df)[["subject", "mean", "n_channels"]].to_dict("list")
    {'subject': ['a', 'b'], 'mean': [2.0, 2.0], 'n_channels': [2, 2]}
    """
    rows = []
    for (region, subject), part in df.groupby([roi, groups], sort=True):
        w = np.ones(len(part)) if weights is None else part[weights].to_numpy(float)
        rows.append({"roi": region, "subject": subject,
                     "mean": float(np.average(part[effect].to_numpy(float), weights=w)),
                     "n_channels": int(len(part))})
    return pd.DataFrame(rows, columns=["roi", "subject", "mean", "n_channels"])


def _png(fig):
    """A matplotlib figure as an <img> with the PNG embedded."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=DPI, bbox_inches="tight", facecolor="white")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f'<img src="data:image/png;base64,{data}" alt="">'


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>%(title)s</title>
<style>%(css)s
 .layout { display: flex; gap: 2em; max-width: 1240px; margin: 0 auto; padding: 1.2em 2em 3em; }
 nav.toc { flex: 0 0 200px; position: sticky; top: 1em; align-self: flex-start; font-size: .9em; }
 nav.toc a { display: block; color: var(--grey); text-decoration: none; padding: .15em 0; } nav.toc a:hover { color: var(--blue); }
 nav.toc a.section { color: var(--ink); font-weight: 600; margin-top: .6em; } nav.toc a.item { padding-left: 1em; }
 main { flex: 1; min-width: 0; max-width: 1000px; margin: 0; padding: 0; }
 h2 { font-size: 1.1em; font-weight: 600; margin: 1.4em 0 .6em; color: var(--ink); } h2:first-child { margin-top: 0; }
 .card img { max-width: 100%%; height: auto; display: block; margin: 0 auto; }
 .card pre { white-space: pre-wrap; font-size: .85em; margin: 0; }
 table.sortable th { cursor: pointer; } table.data.wrap td { white-space: pre-line; }
 .slider { display: flex; align-items: center; gap: .8em; margin-bottom: .5em; color: var(--grey); font-size: .9em; }
 .slider input { flex: 1; } .slider .name { min-width: 8em; color: var(--ink); font-weight: 600; }
 .frames > div { display: none; } .frames > div.on { display: block; }
 .plotly-graph-div { margin: 0 auto; }
 @media (max-width: 800px) { .layout { flex-direction: column; } nav.toc { position: static; flex: none; } }
</style></head><body>
<header class="top">%(wordmark)s<h1>%(title)s</h1><span class="meta">%(date)s</span></header>
<div class="layout">
<nav class="toc">%(toc)s</nav>
<main>%(body)s</main>
</div>
<script>
 document.querySelectorAll('.slider input').forEach(input => {
   const card = input.closest('.card'), frames = card.querySelectorAll('.frames > div'), name = card.querySelector('.slider .name');
   const show = () => { frames.forEach((f, i) => f.classList.toggle('on', i == input.value)); name.textContent = frames[input.value].dataset.name; };
   input.addEventListener('input', show); show();
 });
 document.querySelectorAll('table.sortable th').forEach((th, i) => th.addEventListener('click', () => {
   const tbody = th.closest('table').tBodies[0], dir = th.dataset.dir === 'up' ? -1 : 1;
   th.dataset.dir = dir === 1 ? 'up' : 'down';
   const key = r => { const t = r.cells[i].textContent.trim(), n = parseFloat(t); return isNaN(n) ? t : n; };
   [...tbody.rows].sort((a, b) => { const x = key(a), y = key(b);
     return dir * (typeof x === typeof y ? (x > y) - (x < y) : typeof x === 'number' ? -1 : 1); })
     .forEach(r => tbody.appendChild(r));
 }));
</script></body></html>
"""


class Report:
    """The HTML report of one analysis. `interactive`: plotly figures (None: when plotly imports)."""

    def __init__(self, title, interactive=None):
        self.title = title
        self.interactive = _plotly_available() if interactive is None else bool(interactive)
        if self.interactive and not _plotly_available():
            raise ImportError("interactive=True needs plotly (pip install plotly)")
        self._sections = {}               # section -> [(title, html)], in order
        self._plotlyjs_included = False
        self._ids = itertools.count(1)

    # ------------------------------------------------------------------ generic pieces

    def _add(self, body, title, section):
        self._sections.setdefault(section or title, []).append((title, body))

    def add_text(self, text, title, section=None):
        """A paragraph: what was chosen (permutations, seed, correction, windows)."""
        self._add(f"<p>{_html.escape(str(text))}</p>", title, section)

    def add_pre(self, text, title, section=None):
        """Text kept as written, line by line (a log, a report file)."""
        self._add(f"<pre>{_html.escape(str(text))}</pre>", title, section)

    def add_image(self, path, title, section=None, caption=None):
        """An image file (PNG, JPEG, SVG), embedded: the page stays one file."""
        kind = {".png": "png", ".jpg": "jpeg", ".jpeg": "jpeg", ".svg": "svg+xml"}[
            os.path.splitext(str(path))[1].lower()]
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("ascii")
        body = f'<img src="data:image/{kind};base64,{data}" alt="">'
        if caption:
            body += f"<p class=caption>{_html.escape(caption)}</p>"
        self._add(body, title, section)

    def add_table(self, df, title, section=None, caption=None, bold=None, digits=4, links=None,
                  sortable=False, wrap=False):
        """A DataFrame as an HTML table. `bold`: the name of a boolean column whose True rows are
        shown bold (``significant``). Floats are shown with `digits` significant digits. `links`:
        {column: column of the targets}, its cells made links (the targets' column not shown).
        `sortable`: a click on a column's header sorts the rows by it. `wrap`: long cells wrap (and
        keep their line breaks) instead of widening the table."""
        links = dict(links or {})
        targets = {col: df[target].tolist() for col, target in links.items()}
        df = df.drop(columns=[t for t in links.values() if t in df])
        def cell(v):
            if isinstance(v, (bool, np.bool_)):
                return str(bool(v)), False
            if isinstance(v, (float, np.floating)):
                return ("" if np.isnan(v) else f"{v:.{digits}g}"), True
            if isinstance(v, (int, np.integer)):
                return str(v), True
            return _html.escape("" if v is None else str(v)), False
        flags = df[bold].astype(bool).to_numpy() if bold is not None and bold in df else [False] * len(df)
        numeric = [pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c]) for c in df.columns]
        head = "".join(f'<th{" class=num" if n else ""}>{_html.escape(str(c))}</th>' for c, n in zip(df.columns, numeric))
        rows = []
        for k, (flag, (_, row)) in enumerate(zip(flags, df.iterrows())):
            cells = []
            for col, v in row.items():
                text, num = cell(v)
                if col in targets and targets[col][k]:
                    text = f'<a href="{_html.escape(str(targets[col][k]))}">{text}</a>'
                cells.append(f'<td{" class=num" if num else ""}>{text}</td>')
            rows.append(f'<tr{" class=bold" if flag else ""}>' + "".join(cells) + "</tr>")
        kind = "data" + (" sortable" if sortable else "") + (" wrap" if wrap else "")
        body = f'<div class="scroll"><table class="{kind}"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        if caption:
            body += f"<p class=caption>{_html.escape(caption)}</p>"
        self._add(body, title, section)

    def add_figure(self, fig, title, section=None, caption=None, names=None):
        """A matplotlib figure, embedded; or a list of figures under a slider (`names` labels them,
        `caption` one text or one per figure). The figures are not closed."""
        if isinstance(fig, (list, tuple)):
            names = list(names or [f"{k + 1}" for k in range(len(fig))])
            captions = caption if isinstance(caption, (list, tuple)) else [caption] * len(fig)
            frames = "".join(f'<div data-name="{_html.escape(str(n))}">{_png(f)}'
                             + (f"<p class=caption>{_html.escape(c)}</p>" if c else "") + "</div>"
                             for f, n, c in zip(fig, names, captions))
            body = (f'<div class="slider"><span class="name"></span>'
                    f'<input type="range" min="0" max="{len(fig) - 1}" value="0" step="1"></div>'
                    f'<div class="frames">{frames}</div>')
        else:
            body = _png(fig) + (f"<p class=caption>{_html.escape(caption)}</p>" if caption else "")
        self._add(body, title, section)

    def _add_plotly(self, fig, title, section=None, caption=None):
        include = not self._plotlyjs_included        # plotly's code once, in the first figure
        self._plotlyjs_included = True
        body = fig.to_html(full_html=False, include_plotlyjs=include, config={"displaylogo": False})
        if caption:
            body += f"<p class=caption>{_html.escape(caption)}</p>"
        self._add(body, title, section)

    # ------------------------------------------------------------------ a cluster test

    @staticmethod
    def channels(res, ch_names, times, alpha=0.05):
        """The table of the channels of a cluster test: `p_fwe` (its best cluster), `p_fwe_time`
        (corrected over its own time points only, when the result has it), `significant`, the peak
        of the statistic and its time."""
        tmap = np.asarray(res["tmap"], float)
        peak = np.nanargmax(np.abs(np.nan_to_num(tmap)), axis=1)
        out = pd.DataFrame({"channel": list(ch_names),
                            "p_fwe": np.asarray(res["p_fwe"], float)})
        if "p_fwe_time" in res:
            out["p_fwe_time"] = np.asarray(res["p_fwe_time"], float)
        out["significant"] = np.asarray(res.get("significant", out["p_fwe"] <= alpha), bool)
        out["peak"] = tmap[np.arange(len(tmap)), peak]
        out["peak_time"] = np.asarray(times, float)[peak]
        return out

    def add_cluster(self, res, times, ch_names, title, section=None, alpha=0.05, timecourses=True,
                    statistic="t"):
        """A cluster test over channels x time (:func:`seegma.stats.permutation_cluster_1samp`,
        ``_glm``, ``_nulls``): the image of the statistic (``tmap``, or ``zmap``) with the cells of
        a significant cluster (``p_fwe_map <= alpha``) outlined, the table of the channels, and the
        time course of each channel (`timecourses`)."""
        from seegma.viz import channel_time_image
        times = np.asarray(times, float)
        tmap = np.asarray(res.get("tmap", res.get("zmap")), float)
        sig = np.asarray(res["p_fwe_map"], float) <= alpha if "p_fwe_map" in res else None
        section = section or title
        table = self.channels(res, ch_names, times, alpha)
        caption = f"{statistic} per channel and time; the outline is a cluster with p_fwe <= {alpha}"
        if self.interactive:
            self._add_plotly(self._plotly_image(times, tmap, ch_names, sig, statistic),
                             f"{title}: channels x time", section, caption)
        else:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(8, max(3, 0.18 * len(ch_names) + 1.5)))
            channel_time_image(times, tmap, ch_names=ch_names, ax=ax, sig=sig, cbar_label=statistic)
            self.add_figure(fig, f"{title}: channels x time", section, caption)
            plt.close(fig)
        n_sig = int(table["significant"].sum())
        self.add_table(table, f"{title}: channels", section, bold="significant",
                       caption=f"{n_sig} of {len(table)} channels in a significant cluster (p_fwe <= {alpha})")
        if timecourses:
            if self.interactive:
                self._add_plotly(self._plotly_timecourses(times, tmap, ch_names, sig, statistic),
                                 f"{title}: time course of a channel", section)
            else:
                import matplotlib.pyplot as plt
                figs = self._timecourse_figures(times, tmap, ch_names, sig, statistic)
                self.add_figure(figs, f"{title}: time course of a channel", section, names=list(ch_names),
                                caption=[f"p_fwe = {p:.3g}" for p in table["p_fwe"]])
                for fig in figs:
                    plt.close(fig)

    @staticmethod
    def _timecourse_figures(times, tmap, ch_names, sig, statistic):
        import matplotlib.pyplot as plt
        figs = []
        lim = float(np.nanmax(np.abs(tmap))) * 1.05 or 1.0
        for k, name in enumerate(ch_names):
            fig, ax = plt.subplots(figsize=(7, 2.8))
            ax.plot(times, tmap[k], color="k", lw=1)
            if sig is not None and sig[k].any():
                ax.fill_between(times, -lim, lim, where=sig[k], color=GROUP_COLOR, alpha=0.15, lw=0)
            ax.axhline(0, color="0.6", lw=0.6)
            ax.axvline(0, color="0.6", lw=0.6)
            ax.set(xlabel="time (s)", ylabel=statistic, ylim=(-lim, lim))
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            fig.tight_layout()
            figs.append(fig)
        return figs

    @staticmethod
    def _plotly_image(times, tmap, ch_names, sig, statistic):
        import plotly.graph_objects as go
        v = float(np.nanpercentile(np.abs(tmap), 99)) or 1.0
        fig = go.Figure(go.Heatmap(z=tmap, x=times, y=list(ch_names), zmin=-v, zmax=v,
                                   colorscale="RdBu_r", colorbar=dict(title=statistic),
                                   hovertemplate="%{y}<br>%{x:.3f} s<br>" + statistic + " = %{z:.2f}<extra></extra>"))
        if sig is not None and sig.any():
            fig.add_trace(go.Contour(z=sig.astype(float), x=times, y=list(ch_names), showscale=False,
                                     contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
                                     line=dict(color="black", width=1), hoverinfo="skip",
                                     name="significant cluster"))
        fig.add_vline(x=0, line=dict(color="black", width=1))
        fig.update_layout(xaxis_title="time (s)", yaxis_title="channel", template="simple_white",
                          height=max(300, 18 * len(ch_names) + 120), margin=dict(l=90, r=20, t=20, b=50))
        return fig

    @staticmethod
    def _plotly_timecourses(times, tmap, ch_names, sig, statistic):
        """One figure, a menu choosing the channel shown."""
        import plotly.graph_objects as go
        fig = go.Figure()
        lim = float(np.nanmax(np.abs(tmap))) * 1.05 or 1.0
        for k, name in enumerate(ch_names):
            fig.add_trace(go.Scatter(x=times, y=tmap[k], mode="lines", name=name, visible=(k == 0),
                                     line=dict(color="black", width=1),
                                     hovertemplate="%{x:.3f} s<br>" + statistic + " = %{y:.2f}<extra></extra>"))
            if sig is not None and sig[k].any():
                for sign in (1, -1):
                    fig.add_trace(go.Scatter(x=times, y=np.where(sig[k], sign * lim, np.nan), mode="lines",
                                             name=f"{name}: significant", visible=(k == 0), hoverinfo="skip",
                                             fill="tozeroy", line=dict(width=0), fillcolor="rgba(178,24,43,0.15)",
                                             showlegend=False))
        owners = [t.name.split(":")[0] for t in fig.data]
        buttons = [dict(label=name, method="update", args=[{"visible": [o == name for o in owners]}])
                   for name in ch_names]
        fig.update_layout(updatemenus=[dict(buttons=buttons, x=0, y=1.18, xanchor="left")],
                          xaxis_title="time (s)", yaxis_title=statistic, yaxis_range=[-lim, lim],
                          template="simple_white", showlegend=False, height=320,
                          margin=dict(l=60, r=20, t=50, b=50))
        fig.add_hline(y=0, line=dict(color="grey", width=0.6))
        fig.add_vline(x=0, line=dict(color="grey", width=0.6))
        return fig

    # ------------------------------------------------------------------ the group test

    def add_group(self, table, title, df=None, section=None, groups="subject", roi="roi",
                  effect="effect", weights=None, estimate="estimate_signflip", ylabel="effect"):
        """The table of :func:`seegma.stats.group_signflip` (significant regions bold) and, with
        `df` (the channel table the test was given), one dot per subject in each region - the mean
        of its channels (:func:`subject_means`) - with the region's `estimate` drawn bold beside the
        dots and the 95 % confidence interval of the subjects' means around it (t-based: a
        description, the inference is in the table)."""
        section = section or title
        self.add_table(table, f"{title}: regions", section, bold="significant")
        if df is None:
            return
        means = subject_means(df, groups=groups, roi=roi, effect=effect, weights=weights)
        regions = [r for r in table["roi"] if r in set(means["roi"])]
        est = dict(zip(table["roi"], table[estimate])) if estimate in table else {}
        caption = ("one dot per subject (the mean of its channels); bold: the estimate of the test, "
                   "with the 95 % CI of the subjects' means")
        if self.interactive:
            self._add_plotly(self._plotly_dots(means, regions, est, ylabel), f"{title}: subjects", section, caption)
        else:
            import matplotlib.pyplot as plt
            fig, ax = plt.subplots(figsize=(max(4, 1.2 * len(regions) + 1.5), 3.6))
            self._dots(ax, means, regions, est, ylabel)
            self.add_figure(fig, f"{title}: subjects", section, caption)
            plt.close(fig)

    @staticmethod
    def _ci(values):
        from scipy import stats
        values = np.asarray(values, float)
        if len(values) < 2:
            return 0.0
        return float(stats.t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values)))

    def _dots(self, ax, means, regions, est, ylabel):
        rng = np.random.default_rng(0)
        for k, region in enumerate(regions):
            part = means[means["roi"] == region]
            x = k + rng.uniform(-0.12, 0.12, len(part))
            ax.scatter(x, part["mean"], color=DOT_COLOR, s=22, alpha=0.8, zorder=2)
            centre = est.get(region, part["mean"].mean())
            ax.errorbar(k + 0.3, centre, yerr=self._ci(part["mean"]), fmt="o", color=GROUP_COLOR,
                        ms=7, lw=2, capsize=3, zorder=3)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_xticks(range(len(regions)), regions)
        ax.set(ylabel=ylabel)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.figure.tight_layout()

    def _plotly_dots(self, means, regions, est, ylabel):
        import plotly.graph_objects as go
        fig = go.Figure()
        rng = np.random.default_rng(0)
        for k, region in enumerate(regions):
            part = means[means["roi"] == region]
            x = k + rng.uniform(-0.12, 0.12, len(part))
            fig.add_trace(go.Scatter(x=x, y=part["mean"], mode="markers", name=region,
                                     marker=dict(color=PLOTLY_DOT, size=8, opacity=0.8),
                                     customdata=np.c_[part["subject"], part["n_channels"]],
                                     hovertemplate="%{customdata[0]}: %{y:.3g} (%{customdata[1]} channels)<extra>"
                                                   + region + "</extra>"))
            centre = est.get(region, part["mean"].mean())
            fig.add_trace(go.Scatter(x=[k + 0.3], y=[centre], mode="markers", name=f"{region}: estimate",
                                     marker=dict(color=GROUP_COLOR, size=11),
                                     error_y=dict(type="data", array=[self._ci(part["mean"])], width=4),
                                     hovertemplate="estimate %{y:.3g}<extra>" + region + "</extra>"))
        fig.update_layout(xaxis=dict(tickvals=list(range(len(regions))), ticktext=list(regions)),
                          yaxis_title=ylabel, template="simple_white", showlegend=False,
                          height=360, margin=dict(l=60, r=20, t=20, b=50))
        fig.add_hline(y=0, line=dict(color="grey", width=0.6))
        return fig

    # ------------------------------------------------------------------ a glass brain

    def add_brain(self, coords, values, title, significant=None, section=None, cbar_label="t", **kwargs):
        """The channels on a 2D glass brain (:func:`seegma.viz.brain_values_2d`: nilearn), the
        non-significant ones dimmed. `coords`: MNI coordinates in mm, one row per channel."""
        import matplotlib.pyplot as plt
        from seegma.viz import brain_values_2d
        display = brain_values_2d(np.asarray(coords, float), np.asarray(values, float),
                                  significant=significant, cbar_label=cbar_label, **kwargs)
        fig = display.frame_axes.figure
        self.add_figure(fig, title, section or title,
                        caption=f"{display.n_dropped} channel(s) without coordinates left out")
        plt.close(fig)

    # ------------------------------------------------------------------ the file

    def html(self):
        """The page as text."""
        toc, body = [], []
        for section, items in self._sections.items():
            sid = f"s{next(self._ids)}"
            toc.append(f'<a class="section" href="#{sid}">{_html.escape(section)}</a>')
            body.append(f'<h2 id="{sid}">{_html.escape(section)}</h2>')
            for title, content in items:
                cid = f"c{next(self._ids)}"
                label = title[len(section) + 2:] if title.startswith(section + ": ") else title
                if label != section:
                    toc.append(f'<a class="item" href="#{cid}">{_html.escape(label)}</a>')
                heading = f"<h3>{_html.escape(label)}</h3>" if label != section else ""
                body.append(f'<div class="card" id="{cid}">{heading}{content}</div>')
        made = f'{time.strftime("%Y-%m-%d %H:%M")} · {_html.escape(code_version())}'
        return PAGE % {"title": _html.escape(self.title), "css": PAGE_CSS, "wordmark": wordmark_svg(),
                       "date": made, "toc": "".join(toc), "body": "".join(body)}

    def save(self, path, overwrite=True):
        """Writes the HTML file; its path."""
        path = str(path)
        if os.path.exists(path) and not overwrite:
            raise FileExistsError(path)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.html())
        return path
