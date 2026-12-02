"""Questions asked in a window, for the steps a person runs from an editor rather than a terminal.

Provenance: preprocessing/functions/bids.py (_ask_yes_no; Flore Boscher).
"""
import logging

__all__ = ["ask_yes_no"]

logger = logging.getLogger(__name__)


def ask_yes_no(title, message, default=False):
    """A yes/no question in a window, on top of the others. True for yes. (tkinter, of the standard
    library: no extra needed.)

    Where no window can be opened (a server with no display), the question is logged and `default`
    is returned, so a step run headless goes on instead of stopping: give the answer that keeps what
    exists. `default=None` raises instead."""
    import tkinter as tk
    from tkinter import messagebox
    try:
        root = tk.Tk()
    except tk.TclError as error:
        if default is None:
            raise
        logger.warning(f'No window can be opened ({error}): "{title}" answered '
                       f'{"yes" if default else "no"} without asking. {message}')
        return default
    root.withdraw()
    root.attributes('-topmost', True)
    try:
        return messagebox.askyesno(title, message, parent=root)
    finally:
        root.destroy()
