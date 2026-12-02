"""Figures that fit the screen they open on: matplotlib text sized to its box, the figure to the screen.

Provenance: preprocessing/functions/electrode_matching.py (_fit_to_screen, _fit_text_blocks,
_block - now text_block; Flore Boscher), for the window that decides electrode names.
"""

__all__ = ["fit_to_screen", "fit_text_blocks", "text_block", "MIN_FONT_PT"]


def fit_to_screen(fig, margin=0.92):
    """Shrink the figure to the screen it opens on, if it is larger (best effort: Qt and Tk only).

    The figure is designed in inches, for the number of proposals and electrodes it shows; a laptop
    screen may be smaller than that, and a window cut by the screen edge hides the Done button. A
    figure with no window (a non-interactive backend) is left as it is.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> from seegma.viz import fit_to_screen
    >>> fig = plt.figure(figsize=(30, 20))
    >>> fit_to_screen(fig)                                      # no window with this backend: left as it is
    >>> fig.get_size_inches().tolist()
    [30.0, 20.0]
    >>> plt.close(fig)
    """
    try:
        window = fig.canvas.manager.window
        if hasattr(window, 'screen'):                                   # Qt
            geometry = window.screen().availableGeometry()
            screen_w, screen_h = geometry.width(), geometry.height()
        else:                                                           # Tk
            screen_w, screen_h = window.winfo_screenwidth(), window.winfo_screenheight()
    except Exception:                                                   # noqa: BLE001
        return
    width, height = fig.get_size_inches()
    scale = min(1.0, margin * screen_w / (width * fig.dpi), margin * screen_h / (height * fig.dpi))
    if scale < 1.0:
        fig.set_size_inches(width * scale, height * scale, forward=True)


# Width of a character, and height of a line, as a share of the font size: what a block of text
# needs, whatever the font (a monospace character is 0.6 em wide; a proportional one is narrower)
CHAR_WIDTH_EM, LINE_HEIGHT_EM = 0.6, 1.3
MIN_FONT_PT = 5


def fit_text_blocks(fig, blocks):
    """Give every block of text the largest font that fits its space, now and on every resize.

    The layout is in fractions of the figure and follows the window; font sizes are in points and
    would not - the text of a figure made for a large screen overlaps on a laptop, and shrinking it
    all by the same factor leaves it unreadable. So each block is sized for its OWN box: `blocks` is
    a list of (texts, box width, box height - both as fractions of the figure -, the characters of
    its longest line, its number of lines, the largest size it may take, in points) - see text_block.
    Returns the function that refits them.

    >>> import matplotlib
    >>> matplotlib.use('Agg')
    >>> import matplotlib.pyplot as plt
    >>> from seegma.viz.layout import fit_text_blocks, text_block
    >>> fig = plt.figure(figsize=(4, 2), dpi=100)
    >>> title = fig.text(0.5, 0.9, 'a rather long title for a small figure', ha='center')
    >>> _ = fit_text_blocks(fig, [text_block([title], 0.9, 0.1, max_pt=30)])
    >>> 5 <= title.get_fontsize() < 30
    True
    """
    def refit(_event=None):
        width_px, height_px = fig.get_size_inches() * fig.dpi
        pt_per_px = 72 / fig.dpi
        for texts, box_w, box_h, n_chars, n_lines, max_pt in blocks:
            size = min(max_pt,
                       box_w * width_px / (CHAR_WIDTH_EM * max(n_chars, 1)) * pt_per_px,
                       box_h * height_px / (LINE_HEIGHT_EM * max(n_lines, 1)) * pt_per_px)
            for text in texts:
                text.set_fontsize(max(MIN_FONT_PT, size))
        fig.canvas.draw_idle()

    refit()
    fig.canvas.mpl_connect('resize_event', refit)
    return refit


def text_block(texts, box_w, box_h, max_pt, n_lines=None):
    """A block for fit_text_blocks: matplotlib `texts` sharing a box of `box_w` x `box_h` (fractions
    of the figure) and a largest size `max_pt`, their longest line and number of lines read from
    them.

    >>> import matplotlib
    >>> matplotlib.use("Agg")
    >>> import matplotlib.pyplot as plt
    >>> from seegma.viz import fit_text_blocks, text_block
    >>> fig = plt.figure(figsize=(4, 2), dpi=100)
    >>> label = fig.text(0.05, 0.5, "a long label that would not fit at 40 points")
    >>> refit = fit_text_blocks(fig, [text_block([label], box_w=0.9, box_h=0.3, max_pt=40)])
    >>> bool(label.get_fontsize() < 40)                         # the largest size at which the line fits its box
    True
    >>> plt.close(fig)
    """
    lines = [line for text in texts for line in text.get_text().split('\n')]
    return (texts, box_w, box_h, max((len(line) for line in lines), default=1),
            n_lines or max(1, max(len(text.get_text().split('\n')) for text in texts)), max_pt)
