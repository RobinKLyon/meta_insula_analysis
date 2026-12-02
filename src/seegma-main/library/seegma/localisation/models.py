"""models.py — a catalogue of electrode models, as a manufacturer's data sheet gives them.

`shafts.seed_shafts` estimates one pitch per lead, which describes a DIXI or an
Ad-Tech lead with evenly spaced contacts and nothing else. Two things break that:

- a lead whose pitch falls outside the search range (10 mm at UAB) is fitted at a
  sub-multiple, with an invented contact between each real pair;
- a lead that is not evenly spaced at all — 3 contacts, a wider gap, 3 more
  (Grenoble) — has no single pitch to find.

A catalogue says what the leads of a centre actually look like, so the fit becomes
"which of these leads is it, and where does it start" instead of "what pitch fits
best". One entry per reference:

    [[model]]
    name = "MM08_09A33D09"       # the manufacturer's reference
    nb_contacts = 9
    contact_distance = 3.9       # CENTRE TO CENTRE: contact + insulator
    contact_length = 2           # optional
    active_length = 33           # optional: checked against the three above

    [[model]]
    name = "dixi-clusters-3-3"   # a lead with clusters: the distances, one per gap
    nb_contacts = 6
    contact_distance = [3.5, 3.5, 10, 3.5, 3.5]

`contact_distance` is the distance between the CENTRES of two neighbouring
contacts — where a CT peak sits — not the insulator between them: a DIXI Microdeep
with 2 mm contacts and 1.5 mm of insulator is 3.5 mm. A single number is the same
distance everywhere; a list gives each gap in turn, and must hold
`nb_contacts - 1` of them.

`contact_length` and `active_length` change nothing in a localisation, which works
on contact centres. They record what the data sheet says and are checked against
the rest: `active_length = (nb_contacts - 1) distances + contact_length`. A model
typed from the wrong row of a catalogue is then caught here rather than in a
patient's anatomy file. They also fill the catalogue faster: a lead of active
length `L`, pitch `p` and contact length `c` has `(L - c) / p + 1` contacts.

Every model is turned into `offsets`, the distance of each contact from the first,
which is the only form used afterwards. Nothing here knows which model a lead is:
that is `shafts.fit_model`.
"""

from __future__ import annotations

import os

import numpy as np

try:                                    # Python >= 3.11
    import tomllib
except ModuleNotFoundError:             # pragma: no cover
    import tomli as tomllib

LENGTH_TOL_MM = 0.5                     # how far a declared active length may sit from the rest
REQUIRED = ("nb_contacts", "contact_distance")


def build_offsets(nb_contacts, contact_distance, what="model"):
    """Contact positions from the first contact: [0, d1, d1+d2, ...], in millimetres.

    `contact_distance` is one distance (the same everywhere) or `nb_contacts - 1` of them.
    """
    if not isinstance(nb_contacts, int) or isinstance(nb_contacts, bool) or nb_contacts < 2:
        raise ValueError(f"{what}: nb_contacts must be a whole number >= 2, got {nb_contacts!r}")
    if isinstance(contact_distance, (list, tuple, np.ndarray)):
        steps = np.asarray(contact_distance, float)
        if len(steps) != nb_contacts - 1:
            raise ValueError(f"{what}: contact_distance lists {len(steps)} distance(s) for {nb_contacts} "
                             f"contacts; it needs {nb_contacts - 1}, one between each pair (or a single "
                             f"number when they are all the same)")
    else:
        if not isinstance(contact_distance, (int, float)) or isinstance(contact_distance, bool):
            raise ValueError(f"{what}: contact_distance must be a number, or a list of "
                             f"{nb_contacts - 1} numbers, got {contact_distance!r}")
        steps = np.full(nb_contacts - 1, float(contact_distance))
    if np.any(steps <= 0):
        raise ValueError(f"{what}: every contact_distance must be > 0, got {list(steps)}")
    return np.concatenate([[0.0], np.cumsum(steps)])


def load_catalogue(path):
    """The models of a TOML catalogue: [{name, nb_contacts, offsets, contact_length, active_length}, ...]."""
    if not path:
        return []
    if not os.path.isfile(path):
        raise FileNotFoundError(f"electrode model catalogue not found: {path}")
    with open(path, "rb") as f:
        data = tomllib.load(f)
    entries = data.get("model") or []
    if isinstance(entries, dict):                       # a single [model] table
        entries = [entries]
    out = []
    for i, m in enumerate(entries, start=1):
        name = str(m.get("name", f"model{i}"))
        what = f"{path}: model {name!r}"
        missing = [k for k in REQUIRED if k not in m]
        if missing:
            raise ValueError(f"{what} has no {' and no '.join(missing)}. A model needs nb_contacts and "
                             f"contact_distance (centre to centre); contact_length and active_length are "
                             f"optional.")
        offsets = build_offsets(m["nb_contacts"], m["contact_distance"], what)
        contact, active = m.get("contact_length"), m.get("active_length")
        for label, value in (("contact_length", contact), ("active_length", active)):
            if value is not None and (not isinstance(value, (int, float))
                                      or isinstance(value, bool) or value <= 0):
                raise ValueError(f"{what}: {label} must be a positive number, got {value!r}")
        if contact is not None and active is not None:
            expected = offsets[-1] + contact
            if abs(active - expected) > LENGTH_TOL_MM:
                raise ValueError(
                    f"{what} does not add up: {len(offsets)} contacts spanning {offsets[-1]:.1f} mm centre "
                    f"to centre, plus a {contact:g} mm contact, give {expected:.1f} mm, not active_length = "
                    f"{active:g}. Check nb_contacts, contact_distance (centre to centre, not the insulator) "
                    f"and the data sheet.")
        out.append(dict(name=name, offsets=offsets, n=len(offsets),
                        contact_length=contact, active_length=active))
    if not out:
        raise ValueError(f"{path}: no [[model]] entry")
    names = [m["name"] for m in out]
    if len(set(names)) != len(names):
        raise ValueError(f"{path}: two models share a name ({sorted({n for n in names if names.count(n) > 1})})")
    return out


def describe(models):
    """One line per model, for a log: name, contacts, span, distances."""
    lines = []
    for m in models:
        steps = np.round(np.diff(m["offsets"]), 2)
        spacing = f"{steps[0]:g} mm" if len(set(steps)) == 1 else "/".join(f"{s:g}" for s in steps)
        extra = f", {m['contact_length']:g} mm contacts" if m.get("contact_length") else ""
        lines.append(f"{m['name']}: {m['n']} contacts over {m['offsets'][-1]:.1f} mm ({spacing}){extra}")
    return lines
