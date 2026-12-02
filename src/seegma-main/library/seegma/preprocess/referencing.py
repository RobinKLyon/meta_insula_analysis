"""
Re-referencing of the intracranial contacts: the bipolar montage of sEEG, each contact minus its
neighbour on the same electrode, and the common average of ECoG, each contact minus the mean of the
contacts of its type - leaving out some, for the interictal discharges they carry.

    bipolar_pairs       (anodes, cathodes): neighbours on one electrode, one bad contact bridged
    bipolar_reference   the montage itself, on an mne Raw, each pair placed halfway between its two
                        contacts
    reference_modes     the reference of each type of contact (cfg.reference), checked: no type is
                        referenced without being said, but the sEEG (bipolar)
    montage_channels    the channels of a recording referenced per type (Montage): the contacts each
                        is made of, and those each common average is taken over

The rest of seegma takes bipolar names such as 'A01-A02' as given; seegma.preprocess.ied's
apply_montage computes a montage from pairs it is handed (bipolar_pairs gives them).

Provenance: preprocessing/functions/epochs.py (step05; Flore Boscher), moved without log_path
(the ``seegma.preprocess.referencing`` logger), the naming convention (cfg.channel_naming) an
argument.
"""
import logging
from dataclasses import dataclass

import numpy as np

from ..naming import CONTACT_TYPES, electrode_key

__all__ = ["bipolar_pairs", "bipolar_reference", "REFERENCES", "REFERENCED_TYPES", "Montage",
           "reference_modes", "montage_channels"]

logger = logging.getLogger(__name__)


def bipolar_pairs(ch_names, convention):
    """(anodes, cathodes) of the bipolar montage: each contact with the next one of the SAME electrode,
    when their numbers differ by 1 or 2 - 2 when the contact between them is bad and was left out, so
    that one bad contact does not cut its electrode in two. `ch_names` are the good contacts, read
    under the naming `convention` (seegma.naming.electrode_key).

    >>> from seegma.preprocess.referencing import bipolar_pairs
    >>> bipolar_pairs(['A01', 'A02', 'A04', 'A08', 'B01', 'B02'], 'plain')
    (['A01', 'A02', 'B01'], ['A02', 'A04', 'B02'])
    """
    contacts = {}
    for ch in ch_names:
        key = electrode_key(ch, convention)
        if key is None or key[1] is None:
            logger.warning(f'{ch}: no contact number, left out of the bipolar montage')
            continue
        contacts.setdefault(key[0], []).append((key[1], ch))
    anodes, cathodes, skipped = [], [], []
    for electrode, numbered in contacts.items():
        numbered.sort()
        for (n1, ch1), (n2, ch2) in zip(numbered[:-1], numbered[1:]):
            if n2 - n1 in (1, 2):
                anodes.append(ch1)
                cathodes.append(ch2)
            else:
                skipped.append(f'{ch1}-{ch2}')
    logger.info(f'{len(anodes)} bipolar pairs on {len(contacts)} electrodes'
                + (f'; not paired (more than one contact apart): {skipped}' if skipped else ''), extra={'to_console': bool(skipped)})
    return anodes, cathodes


def bipolar_reference(raw, convention):
    """The bipolar montage of the good sEEG contacts, each pair placed halfway between its contacts.

    Only the pairs are kept: mne.set_bipolar_reference leaves the contacts no pair used. The pairs
    are bipolar_pairs' (contacts named under `convention`), and `raw` should hold the good contacts
    only.
    """
    anodes, cathodes = bipolar_pairs(raw.ch_names, convention)
    if not anodes:
        logger.error('No bipolar pair could be formed')
        raise ValueError('No two neighbouring good contacts on the same electrode: no bipolar montage.')
    import mne

    montage = raw.get_montage()
    positions = montage.get_positions() if montage is not None else None
    bipolar = mne.set_bipolar_reference(raw, anode=anodes, cathode=cathodes, verbose='error')
    names = [f'{a}-{c}' for a, c in zip(anodes, cathodes)]
    bipolar.pick(names)
    if positions is not None:
        ch_pos = {}
        for name, a, c in zip(names, anodes, cathodes):
            pa, pc = positions['ch_pos'].get(a), positions['ch_pos'].get(c)
            if pa is not None and pc is not None and np.all(np.isfinite(pa)) and np.all(np.isfinite(pc)):
                ch_pos[name] = (np.asarray(pa) + np.asarray(pc)) / 2
        if ch_pos:
            bipolar.set_montage(mne.channels.make_dig_montage(ch_pos=ch_pos,
                                                              coord_frame=positions['coord_frame']),
                                on_missing='ignore', verbose='error')
        logger.info(f'{len(ch_pos)} of the {len(names)} pairs placed halfway between their contacts', extra={'to_console': False})
    logger.info(f'Bipolar montage: {len(names)} channels', extra={'to_console': False})
    return bipolar


# What a type of contact can be referenced to, and the types that are (the others - the EEG, the EOG... - are
# not contacts of the montage)
REFERENCES = ('bipolar', 'car')
REFERENCED_TYPES = CONTACT_TYPES


def reference_modes(reference, ch_types):
    """The reference of each type of contact of a recording whose channels are typed `ch_types`:
    {type: 'bipolar' or 'car'}, in the order the types first appear. `reference` is {type: mode}
    (cfg.reference). The sEEG is bipolar when `reference` does not say - the montage of the pipeline
    before ECoG was typed. Any other type of contact present must be said: how a grid is referenced
    changes what every number computed from it means, so it is never guessed.

    >>> from seegma.preprocess.referencing import reference_modes
    >>> reference_modes({'ecog': 'car'}, ['ecog', 'ecog', 'seeg', 'eeg'])
    {'ecog': 'car', 'seeg': 'bipolar'}
    """
    reference = dict(reference or {})
    unknown = sorted(set(reference) - set(REFERENCED_TYPES))
    if unknown:
        raise ValueError(f'cfg.reference names the type(s) {unknown}: only {list(REFERENCED_TYPES)} are '
                         f'referenced (the contacts of the montage)')
    wrong = {t: m for t, m in reference.items() if m not in REFERENCES}
    if wrong:
        raise ValueError(f'cfg.reference = {wrong}: a type is referenced as one of {list(REFERENCES)} '
                         f"('bipolar': minus the next contact of its electrode; 'car': minus the mean of "
                         f"its type).")
    ch_types = list(ch_types)
    modes = {}
    for kind in dict.fromkeys(ch_types):
        if kind not in REFERENCED_TYPES:
            continue
        if kind in reference:
            modes[kind] = reference[kind]
        elif kind == 'seeg':
            modes[kind] = 'bipolar'
        else:
            raise ValueError(f"This recording holds {ch_types.count(kind)} contacts typed {kind!r}, and "
                             f"cfg.reference does not say how to reference them: add {{'{kind}': 'car'}} "
                             f"(common average) or {{'{kind}': 'bipolar'}} to cfg.reference.")
    return modes


@dataclass(frozen=True)
class Montage:
    """The channels of a recording referenced per type of contact (montage_channels).

    channels    one tuple of contacts per channel, in the order they are written: (anode, cathode) of a
                bipolar channel named 'A01-A02', (contact,) of a common-average one, named as the
                contact
    modes       {type: 'bipolar' or 'car'}
    means       {type: the contacts its common average is taken over} (the types referenced to 'car')
    left_out    {type: the contacts of cfg.car_exclude left out of that mean}: they are kept as
                channels, referenced to the mean of the others
    """
    channels: list
    modes: dict
    means: dict
    left_out: dict

    @property
    def names(self):
        return ['-'.join(contacts) for contacts in self.channels]


def montage_channels(ch_names, ch_types, convention, reference=None, car_exclude=()):
    """The Montage of contacts `ch_names` of types `ch_types` (the good ones: the bad were left
    out), each type referenced as `reference` says (reference_modes). A common average is the mean of
    the contacts of its type but those of `car_exclude` (names as in the recording), which are kept as
    channels: a contact discharging all night carries its discharges to every other if it enters the
    mean. A name of `car_exclude` that is not a contact of a common-average type here is ignored (a
    montage varies from one patient to the next).

    >>> from seegma.preprocess.referencing import montage_channels
    >>> montage = montage_channels(['g1', 'g2', 'g3', 'A1', 'A2'], ['ecog'] * 3 + ['seeg'] * 2, 'plain',
    ...                            {'ecog': 'car'}, car_exclude=['g3'])
    >>> montage.names, montage.means, montage.left_out
    (['g1', 'g2', 'g3', 'A1-A2'], {'ecog': ['g1', 'g2']}, {'ecog': ['g3']})
    """
    ch_names, ch_types = list(ch_names), list(ch_types)
    modes = reference_modes(reference, ch_types)
    excluded = set(car_exclude or ())
    channels, means, left_out = [], {}, {}
    for kind, mode in modes.items():
        of_kind = [ch for ch, t in zip(ch_names, ch_types) if t == kind]
        if mode == 'bipolar':
            anodes, cathodes = bipolar_pairs(of_kind, convention)
            channels += list(zip(anodes, cathodes))
            continue
        means[kind] = [ch for ch in of_kind if ch not in excluded]
        left_out[kind] = [ch for ch in of_kind if ch in excluded]
        if len(means[kind]) < 2:
            raise ValueError(f'The common average of the {len(of_kind)} {kind} contacts is taken over '
                             f'{len(means[kind])} of them (cfg.car_exclude leaves out {left_out[kind]}): '
                             f'a mean of fewer than two contacts is not a reference')
        channels += [(ch,) for ch in of_kind]
    return Montage(channels, modes, means, left_out)
