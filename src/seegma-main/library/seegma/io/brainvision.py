"""
BrainVision (.vhdr): the acquisition filters its header states. mne reads the rest (seegma.io.formats,
mne_lazy_entry); it also reads these filters into raw.info, but there a filter not engaged and a
filter not stated both become 0 Hz / the Nyquist frequency, which BIDS writes differently.
"""
import logging
import math
import re

from .formats import filter_of_most_channels

__all__ = ["read_vhdr_hardware_filters"]

logger = logging.getLogger(__name__)

# The table BrainVision Recorder writes in the [Comment] section, one row per channel:
#   #     Name      Phys. Chn.    Resolution / Unit   Low Cutoff [s]   High Cutoff [Hz]   Notch [Hz]
#   1     Fp1         1                0.1 µV             10              1000              Off
# Low Cutoff is the high-pass, High Cutoff the low-pass; a cutoff in [s] is a time constant.
_TABLE_HEADER = re.compile(r'^#\s+Name\s.*Low Cutoff', re.MULTILINE)
_COLUMNS = {'HighPass': 'Low Cutoff', 'LowPass': 'High Cutoff'}


def _cutoff_hz(value, in_seconds):
    """A cutoff of the table in Hz: 0 for DC or Off (not engaged), None when not stated."""
    if value in ('DC', 'Off'):
        return 0.0
    try:
        number = float(value.replace(',', '.'))
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    if in_seconds and number > 0:
        return 1 / (2 * math.pi * number)
    return number


def read_vhdr_hardware_filters(vhdr_path):
    """The acquisition filters a BrainVision recording states, as cfg.hardware_filters declares them -
    {'HighPass': 0.0159, 'LowPass': 1000.0} - or None when its header has no table of them (a file
    exported by another program). Registry key 'hardware_filters' of .vhdr.

    The setting most data channels share (seegma.io.formats.filter_of_most_channels); DC or Off is a
    filter not engaged (None), a time constant in seconds is turned into Hz (1 / 2 pi tau). The online
    software filters of the Recorder, listed apart, are not the amplifier's and are not read.
    """
    with open(vhdr_path, 'rb') as f:
        text = f.read().decode('utf-8', errors='replace')
    found = _TABLE_HEADER.search(text)
    if found is None:
        logger.info(f'{vhdr_path} states no acquisition filters')
        return None
    lines = text[found.start():].splitlines()
    columns = re.split(r'\s{2,}', lines[0].strip())
    rows = []
    for line in lines[1:]:
        if not re.match(r'\s*\d+\s', line):
            break
        rows.append(line.split())
    filters = {}
    for name, title in _COLUMNS.items():
        index = next((i for i, column in enumerate(columns) if column.startswith(title)), None)
        if index is None:
            continue
        # counted from the end: a channel name or a unit can hold a space, the cutoffs cannot
        from_end = len(columns) - index
        in_seconds = '[s]' in columns[index]
        filter_of_most_channels(filters, name, [_cutoff_hz(row[-from_end], in_seconds)
                                                if len(row) >= from_end else None for row in rows])
    return filters or None
