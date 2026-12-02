"""
The figures of a scored night.

    plot_hypnograms     one hypnogram per scoring (SleepSEEG, YASA without its artefacts, the stage
                        kept), on the clock of the night, N2 and N3 apart or together
    plot_confusion      SleepSEEG against YASA: the epochs of each pair of stages, N2 and N3 apart
                        and together, with Cohen's kappa
    plot_donuts         the share of each stage kept (by both methods: where they agree), N2 and N3
                        apart and together

Each returns a matplotlib Figure, which the caller saves and closes.

Provenance: seeg_automaticsleepscoring/matlabScripts/subFunctions/plotHypnogram.m,
plotConfusionMatrix.m, plotDonutProportion.m (J.-B. Eichenlaub, F. Boscher): the two versions
of each figure (N2 and N3 apart, together) as two panels of one; the hypnogram on the clock.
"""
import numpy as np

from .hypnogram import cohen_kappa, confusion_matrix
from .sleepseeg import STAGES

__all__ = ["plot_hypnograms", "plot_confusion", "plot_donuts"]

# height of each stage on a hypnogram, deep sleep at the bottom; -1 (no stage) above wake
_LEVELS = {3: -3, 2: -2, 1: -1, 4: 0, 0: 1, -1: 2}
_LEVELS_N2N3 = {3: -2, 2: -2, 1: -1, 4: 0, 0: 1, -1: 2}     # N2 and N3 together
_COLOURS = {"wake": (0, 0, 0), "N1": (.3, .7, .9), "N2": (0, .2, .9), "N3": (0, .1, .5),
            "N2/N3": (0, .1, .5), "REM": (1, 0, 0), "none": (.3, .3, .3)}


def _names(stages, merge):
    """The text of each stage code (-1: 'none', NaN: None), N3 as N2/N3 when `merge`."""
    out = []
    for value in np.asarray(stages, dtype=float):
        if np.isnan(value):
            out.append(None)
        elif value < 0:
            out.append("none")
        elif merge and value in (2, 3):
            out.append("N2/N3")
        else:
            out.append(STAGES[int(value)])
    return out


def plot_hypnograms(times, rows, title="", merge=False, span=None, spans=None, chosen=(), night=None):
    """A hypnogram per scoring: `rows` [(name, stages, what -1 means)], `times` the start of each
    epoch (datetimes). REM in red; -1 drawn above wake; N2 and N3 on one level when `merge`. `span`
    (start, end), datetimes: a period shaded on every row - the baseline period suggested; `spans`,
    one per row (None: none), a period of its own on each. A third item, (start, end, 'run-01'), is
    written above the period. `chosen`: the pieces of the baseline period given (the preproc table),
    shaded in blue on every row, each (start, end) or (start, end, 'run-01'). `night`: (start, end)
    of the night proper (cfg.sleep_night_runs: the epochs SleepSEEG normalises its features over),
    two dashed vertical lines on every row; None, none."""
    import matplotlib.pyplot as plt
    from matplotlib.dates import DateFormatter

    times = np.asarray(times)
    if len(times):      # the last epoch drawn to its end
        times = np.append(times, times[-1] + (times[-1] - times[-2] if len(times) > 1 else
                                              np.timedelta64(30, 's')))
    if spans is None:
        spans = [span] * len(rows)
    fig, axes = plt.subplots(len(rows), 1, figsize=(11, 2.6 * len(rows)), sharex=True, squeeze=False)
    for ax, (name, stages, none_label), shaded in zip(axes[:, 0], rows, spans):
        stages = np.asarray(stages, dtype=float)
        stages = np.append(stages, stages[-1]) if len(stages) else stages
        levels = _LEVELS_N2N3 if merge else _LEVELS
        level = np.array([np.nan if np.isnan(s) else levels[int(s)] for s in stages])
        ax.step(times, level, where="post", color=(.2, .2, .2), linewidth=1)
        rem = np.where(stages == 4, level, np.nan)
        ax.step(times, rem, where="post", color=(1, .2, .2), linewidth=2.5)
        if merge:
            ax.set_yticks([-2, -1, 0, 1, 2])
            ax.set_yticklabels(["N2/N3", "N1", "REM", "Wake", none_label])
            ax.set_ylim(-2.5, 2.5)
        else:
            ax.set_yticks([-3, -2, -1, 0, 1, 2])
            ax.set_yticklabels(["N3", "N2", "N1", "REM", "Wake", none_label])
            ax.set_ylim(-3.5, 2.5)
        ax.set_ylabel("Stage")
        ax.set_title(f"{title} - {name}" if title else name, fontsize=10)
        if shaded is not None:
            ax.axvspan(shaded[0], shaded[1], color=(.2, .7, .3), alpha=.3, linewidth=0,
                       label="suggested baseline")
            if len(shaded) > 2:
                ax.text(shaded[0], ax.get_ylim()[1], f" {shaded[2]}", color=(.1, .45, .2), fontsize=8,
                        ha="left", va="top")
        for k, piece in enumerate(chosen):
            ax.axvspan(piece[0], piece[1], color=(.2, .4, .85), alpha=.3, linewidth=0,
                       label="baseline (preproc table)" if k == 0 else None)
            if len(piece) > 2:
                ax.text(piece[0], ax.get_ylim()[0], f" {piece[2]}", color=(.1, .25, .6), fontsize=8,
                        ha="left", va="bottom")
        if night is not None:
            for k, bound in enumerate(night[:2]):
                ax.axvline(bound, color=(.45, .2, .6), linestyle="--", linewidth=1.2,
                           label="night proper (SleepSEEG normalisation)" if k == 0 else None)
        if shaded is not None or len(chosen) or night is not None:
            ax.legend(loc="upper right", fontsize=8)
    axes[-1, 0].xaxis.set_major_formatter(DateFormatter("%H:%M"))
    axes[-1, 0].set_xlabel("Time")
    fig.tight_layout()
    return fig


def plot_confusion(stage_seeg, stage_psg, title="", rows_name="SleepSEEG", columns_name="YASA", none_name="Art"):
    """SleepSEEG (rows) against YASA without its artefacts (columns, 'Art' for -1), N2 and N3 apart
    (left) and together (right); each panel titled with Cohen's kappa over the epochs both scored.
    `rows_name`, `columns_name`: the scorings to name on the axes when they are others, `none_name`
    what -1 is called then ('Art' for YASA's artefacts, 'None' for an epoch not scored)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, merge in zip(axes, (False, True)):
        order = ["wake", "N1"] + (["N2/N3"] if merge else ["N2", "N3"]) + ["REM", "none"]
        rows, columns = _names(stage_seeg, merge), _names(stage_psg, merge)
        counts = confusion_matrix(rows, columns, order)
        kappa = cohen_kappa(counts[:-1, :-1])
        ax.imshow(counts, cmap="Blues", aspect="auto")
        labels = order[:-1] + [none_name]
        ax.set_xticks(range(len(order)), labels)
        ax.set_yticks(range(len(order)), labels)
        ax.set_xlabel(columns_name)
        ax.set_ylabel(rows_name)
        high = counts.max() * 0.6 if counts.size else 0
        for i in range(len(order)):
            for j in range(len(order)):
                ax.text(j, i, str(counts[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if counts[i, j] > high else "black")
        ax.set_title(f"{'N2 and N3 together' if merge else 'N2 and N3 apart'} - kappa {kappa:.2f}",
                     fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def plot_donuts(stages, stages_n2n3, title="", none_label="No consensus"):
    """The epochs of each stage kept, and those without one (-1, `none_label`: 'No consensus' where
    the two methods disagree, 'Artefact' for YASA), N2 and N3 apart (left, `stages`) and together
    (right, `stages_n2n3`: stage_final_N2N3 for both methods, otherwise the same as `stages`)."""
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, panel, merge in zip(axes, (stages, stages_n2n3), (False, True)):
        names = _names(panel, merge)
        order = ["REM"] + (["N2/N3"] if merge else ["N3", "N2"]) + ["N1", "wake", "none"]
        counts = [sum(1 for n in names if n == label) for label in order]
        shown = [(c, label) for c, label in zip(counts, order) if c]
        if shown:
            values, labels = zip(*shown)
            ax.pie(values, labels=[f"{none_label if l == 'none' else l} ({v})" for v, l in shown],
                   colors=[_COLOURS[l] for l in labels], startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.25, edgecolor="white", linewidth=3),
                   textprops=dict(fontsize=9))
        ax.set_title("N2 and N3 together" if merge else "N2 and N3 apart", fontsize=10)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
