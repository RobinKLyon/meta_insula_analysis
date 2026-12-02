"""version.py — which seegma made an output: its version and its commit.

Every quality check carries it (the localisation's QC page, figures and benchmark, the figures of the
preprocessing, the HTML reports), so that a figure looked at months later says which code drew it:

    code_version()   'seegma 0.3.0 @ 2d8487d', '+dirty' with uncommitted changes to tracked files, the
                     commit left out when the library is not in a git checkout
    stamp(fig)       the same, in small grey type in a figure's bottom-right corner

The commit is read with `git -c safe.directory=*`: on the lab servers /opt/seegma belongs to one
account and is run by every other, and git refuses a repository another user owns unless told not to.
"""

import os
import subprocess

_code = None


def code_version():
    """The code that runs: 'seegma 0.3.0 @ 2d8487d', '+dirty' when tracked files have uncommitted changes,
    the commit left out when the library is not in a git checkout. Read once per process.

    >>> code_version().startswith("seegma ")
    True
    """
    global _code
    if _code is None:
        from seegma import __version__
        here = os.path.dirname(os.path.abspath(__file__))
        git = ["git", "-c", "safe.directory=*"]
        try:
            commit = subprocess.run(git + ["rev-parse", "--short", "HEAD"], cwd=here, text=True,
                                    capture_output=True, timeout=10, check=True).stdout.strip()
            dirty = subprocess.run(git + ["status", "--porcelain", "--untracked-files=no"], cwd=here,
                                   text=True, capture_output=True, timeout=10, check=True).stdout.strip()
            _code = f"seegma {__version__} @ {commit}" + ("+dirty" if dirty else "")
        except (OSError, subprocess.SubprocessError):
            _code = f"seegma {__version__}"
    return _code


def stamp(fig):
    """`code_version()` in the bottom-right corner of a matplotlib figure, small and grey, outside the
    axes as far as the figure allows. Returns the figure.

    >>> import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    >>> fig = stamp(plt.figure()); fig.texts[-1].get_text() == code_version()
    True
    >>> plt.close(fig)
    """
    fig.text(0.995, 0.005, code_version(), ha="right", va="bottom", fontsize=6, color="0.5")
    return fig
