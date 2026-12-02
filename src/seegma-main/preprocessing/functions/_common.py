"""Imports shared by every module of the package (`from ._common import *`).

No function reads cfg.py: the step script loads it (functions/config.py) and passes on what each
function needs. Importing the package reads none.

matplotlib is switched to Qt before mne or pyplot is imported, so the inspection windows (step01
crop, step03 channels) open in the mne-qt browser - or to Agg on a machine without a screen (a
server), where the figures are only saved.
"""
# standard library
import ast
import gc
import json
import logging
import os
import sys
import re
import time
from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, List, Tuple

# scientific stack - matplotlib's backend must be set before mne / pyplot are imported
import numpy as np
import pandas as pd
import psutil  # available RAM, to size the chunks of step01 (seegma.chunking)
import matplotlib
# Qt for the windows of the pipeline (crop, electrode names, visual inspection) - when there is a
# screen to show them on. A server has none (no DISPLAY on Linux): Qt cannot even create a figure
# there, while Agg draws it in memory and saves it as png. MPLBACKEND, when set (docs/server_jobs.md#the-long-steps
# sets Agg), has the last word: matplotlib.use would otherwise override it.
HEADLESS = sys.platform.startswith('linux') and not (os.environ.get('DISPLAY')
                                                     or os.environ.get('WAYLAND_DISPLAY'))
if not os.environ.get('MPLBACKEND'):
    matplotlib.use('Agg' if HEADLESS else 'Qt5Agg')
import mne
# mne-qt-browser (lazy-loaded, smooth OpenGL rendering) where Qt can run
if not HEADLESS and 'qt' in matplotlib.get_backend().lower():
    mne.viz.set_browser_backend('qt')
import matplotlib.pyplot as plt
from mne_bids import BIDSPath

from logger_config import setup_logger


def can_show_windows():
    """A window can be shown: a screen, and an interactive matplotlib backend - not Agg, which only
    draws in memory and saves (a server, MPLBACKEND=Agg, the test suite). The steps that ask
    something in a window (step02's trigger corrections, step06's viewer) check it first, and do
    without the window otherwise - on Windows too, where HEADLESS alone is always False."""
    backend = matplotlib.get_backend().lower()
    return not HEADLESS and any(b in backend for b in ('qt', 'tk', 'wx', 'gtk', 'macosx'))
