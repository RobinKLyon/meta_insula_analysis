"""A small Neuralynx folder written for the tests: what Pegasus writes, at a low rate and on two
channels (the real recordings are too big for the repository). Nothing here comes from a patient.

    a1.ncs, a2.ncs          the first files: a stretch of 6 records (3 s), its records from the 4th
                            moved by 0.1 ms (a jitter, not a gap), then a gap of 3 s and a stretch of
                            4 records (2 s)
    a1_0001.ncs, a2_0001    the files after the first Stop: a stretch of 1 record (0.5 s, shorter
                            than a run), a gap of 2 s, a stretch of 4 records
    HP_x.ncs                a channel configured but not recorded: its header only
    aa_tt1.ncs              a micro-electrode, at twice the rate
    Events.nev              Starting Recording 0.2 ms before the first sample, a TTL of value 4 in the
                            second stretch, an event during the gap
"""
import os

import numpy as np

SFREQ = 1024                    # 512 samples per record: half a second
RECORD_US = 500_000
T0_US = 1_780_396_806_000_000   # 2026-06-02 10:40:06 (as Pegasus writes it: wall-clock time)
GAIN_UV = -0.09765625           # ADBitVolts 0.09765625 uV, InputInverted True
STRETCHES = {'': [(T0_US, 6), (T0_US + 6 * RECORD_US + 3_000_000, 4)],
             '0001': [(T0_US + 60_000_000, 1), (T0_US + 60_000_000 + RECORD_US + 2_000_000, 4)]}
JITTER_US = 100                 # from the 4th record of the first stretch
TTL_US = STRETCHES[''][1][0] + 1_250_000     # 1.25 s into the second stretch
GAP_EVENT_US = T0_US + 6 * RECORD_US + 1_000_000

NCS_DTYPE = np.dtype([('timestamp', '<u8'), ('channel_id', '<u4'), ('sample_rate', '<u4'),
                      ('nb_valid', '<u4'), ('samples', '<i2', (512,))])
NEV_DTYPE = np.dtype([('reserved', '<i2'), ('system_id', '<i2'), ('data_size', '<i2'), ('timestamp', '<u8'),
                      ('event_id', '<i2'), ('ttl_input', '<i2'), ('crc_check', '<i2'), ('dummy1', '<i2'),
                      ('dummy2', '<i2'), ('extra', '<i4', (8,)), ('event_string', 'S128')])


def _header(lines):
    text = '######## Neuralynx Data File Header\r\n' + ''.join(f'-{line}\r\n' for line in lines)
    return text.encode('latin-1').ljust(16384, b'\x00')


def ncs_header(name, channel, sfreq=SFREQ):
    return _header(['FileType NCS', 'FileVersion 3.4', 'TimeCreated 2026/06/02 12:30:52',
                    'TimeClosed 2026/06/02 12:44:19', 'RecordSize 1044', 'ApplicationName Pegasus "2.3.1 "',
                    'AcquisitionSystem Micromed ATLAS', f'SamplingFrequency {sfreq}', 'ADMaxValue 32767',
                    'ADBitVolts 0.000000097656250000000005', f'AcqEntName {name}', 'NumADChannels 1',
                    f'ADChannel {channel}', 'InputRange 3200', 'InputInverted True',
                    'DSPLowCutFilterEnabled True', 'DspLowCutFrequency 0.1', 'DspLowCutNumTaps 0',
                    'DspLowCutFilterType DCO', 'DSPHighCutFilterEnabled True', 'DspHighCutFrequency 1000',
                    'DspHighCutNumTaps 256', 'DspHighCutFilterType FIR', 'DspDelayCompensation Enabled'])


def samples(channel, n):
    """The int16 a channel holds, sample after sample over its stretches: a ramp of its own."""
    return ((np.arange(n) * 7 + 300 * channel) % 2000 - 1000).astype(np.int16)


def write_ncs(path, name, channel, stretches, sfreq=SFREQ, jitter=False):
    record_us = 512 * 1_000_000 // sfreq
    n_records = sum(n for _, n in stretches)
    records = np.zeros(n_records, dtype=NCS_DTYPE)
    stamps = np.concatenate([start + record_us * np.arange(n) for start, n in stretches])
    if jitter:
        stamps[3:stretches[0][1]] += JITTER_US
    records['timestamp'] = stamps
    records['channel_id'], records['sample_rate'], records['nb_valid'] = channel, sfreq, 512
    records['samples'] = samples(channel, n_records * 512).reshape(n_records, 512)
    with open(path, 'wb') as f:
        f.write(ncs_header(name, channel, sfreq))
        f.write(records.tobytes())


def write_nev(path, events):
    records = np.zeros(len(events), dtype=NEV_DTYPE)
    for i, (stamp, ttl, text) in enumerate(events):
        records[i]['data_size'], records[i]['timestamp'] = 2, stamp
        records[i]['event_id'], records[i]['ttl_input'] = (11 if ttl else 19), ttl
        records[i]['event_string'] = text.encode('latin-1')
    with open(path, 'wb') as f:
        f.write(_header(['FileType Event', 'FileVersion 3.2', 'TimeCreated 2026/06/02 12:31:00',
                         'TimeClosed 2026/06/02 12:44:18', 'RecordSize 184', 'ApplicationName Pegasus "2.3.1 "',
                         'AcquisitionSystem Micromed ATLAS', 'AcqEntName Events']))
        f.write(records.tobytes())


def write_pegasus_folder(folder):
    """The folder described in this module's docstring; returns its path."""
    os.makedirs(folder, exist_ok=True)
    for channel, name in enumerate(('a1', 'a2')):
        write_ncs(os.path.join(folder, f'{name}.ncs'), name, channel, STRETCHES[''], jitter=True)
        write_ncs(os.path.join(folder, f'{name}_0001.ncs'), name, channel, STRETCHES['0001'])
    with open(os.path.join(folder, 'HP_x.ncs'), 'wb') as f:
        f.write(ncs_header('HP_x', 9))
    write_ncs(os.path.join(folder, 'aa_tt1.ncs'), 'aa_tt1', 30, [(T0_US, 6)], sfreq=2 * SFREQ)
    write_nev(os.path.join(folder, 'Events.nev'),
              [(T0_US - 200, 0, 'Starting Recording'), (GAP_EVENT_US, 0, 'a note during the stop'),
               (TTL_US, 4, 'TTL Input on AcqSystem1_0 board 0 port 0 value (0x0004).')])
    with open(os.path.join(folder, 'PegasusLogFile.txt'), 'w') as f:
        f.write('not read\n')
    return folder
