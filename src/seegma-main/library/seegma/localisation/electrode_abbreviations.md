# Electrode name abbreviations

An electrode has as many names as there are tools that write one:

| written by | looks like | example |
|---|---|---|
| the implantation plan (ROSA), so `generate_anatomy_file.py` and the anatomy file | the region, nearly spelt out, lower case | `lantcg`, `lmidhc`, `lbasaltemp` |
| the acquisition software, so the recording's channels | an upper-case abbreviation | `LACG`, `LAH`, `LBT` |

The plan also numbers its trajectories, and that number reaches the name in two shapes — `10^RPH`
with a caret, `10pof` and `1LTP-Occ` glued to it, both seen at UAB. It is dropped on both sides
(`naming.rosa_shaft_name`, `anatomy._electrode_name_to_contact`), so it never reaches a contact name:
a lead is `RPH`, `pof`, `LTP-Occ`. It says in which order the trajectories were planned, nothing
about the electrode.

Nothing forces the two to agree, and neither can be deduced from the images: one comes from the
neurosurgeon's plan, the other from how the electrodes were plugged in and typed into the
amplifier. The preproc pipeline bridges them with one table per subject
(`sub-XX_electrode_names.csv`, `cfg.anat_name_matching`), whose proposals you validate.
This file is the glossary those proposals are now **ranked** with
(`seegma.naming.ABBREVIATIONS`): each name is read as abbreviations and expanded before the two
are compared, because plain string likeness pairs `LA` with `lantcg` as readily as with `lamy`. On
one UAB subject that took the proposals from 8 right out of 14 to 14 out of 14. The glossary ranks;
it never decides — every pair is still validated by hand.

## How a name is built

    <side><position><structure>          LACG = L + A + CG = left anterior cingulate gyrus

The side is always there, the position often, the structure always. The plan name is built the same
way, spelt out: `l` + `ant` + `cg`.

## Side

| code | means | plan name |
|---|---|---|
| `L` | left | `l…` |
| `R` | right | `r…` |

## Position along the structure

| code | means | plan name |
|---|---|---|
| `A` | anterior | `ant…` |
| `M` | mid | `mid…` |
| `P` | posterior | `post…` |
| `S` | superior | `sup…` |
| `I` | inferior | `inf…` |
| `B` | basal | `bas…` |

`A` and `P` on a hippocampal electrode mean its head and its body or tail: an `LAH` lead ends in the
hippocampal **head**, an `LPH` lead in the body — which is how the two are told apart when both have
the same number of contacts.

## Structure

| code | structure | plan name |
|---|---|---|
| `A` (alone after the side) | amygdala | `amy` |
| `H`, `HC`, `HIP` | hippocampus | `hc`, `hip` |
| `CG` | cingulate gyrus | `cg` |
| `IN`, `INS` | insula | `ins` |
| `OF`, `OFC` | orbitofrontal cortex | `ofc` |
| `BT` | basal temporal (fusiform, inferior temporal) | `basaltemp` |
| `TP` | temporal pole | `temppole` |
| `SMA` | supplementary motor area | `sma` |
| `PRCG` | precentral gyrus | `precg` |
| `POCG` | postcentral gyrus | `postcg` |

`LA` is the one ambiguity worth knowing: read on its own it is *left amygdala*, but it is also the
prefix of every left anterior electrode. Its number of contacts and the region of its contacts tell
which it is.

## After a dash

A plan name can go on after a dash: `RPI-PUL-CM-BF`, `RAI-GP-STN`. Two kinds of parts follow:

- the **electrode model**: `BF` is Behnke-Fried (a macro-micro electrode, with microwires). It says
  nothing about where the electrode is, and is left out of the comparison
  (`seegma.naming.ELECTRODE_MODELS`);
- the other parts (`PUL`, `CM`, `GP`, `STN`) name deep structures, which the recording's
  abbreviation does not repeat.

The two names are therefore compared both whole (model left out: `RPI-PUL-CM`) and on the part
before the first dash (`RPI`), and the better score counts (`seegma.naming._cores`). Leaving out
`BF` alone takes `RPIN` / `RPI-PUL-CM-BF` from 0.43 to 0.50, at the proposal threshold; the part
before the dash takes it to 0.88.

## Examples

| channel | reads as | plan name |
|---|---|---|
| `LA` | left amygdala | `lamy` |
| `LACG` | left anterior cingulate gyrus | `lantcg` |
| `LAMCG` | left anterior mid cingulate gyrus | `lantmidcg` |
| `LPCG` | left posterior cingulate gyrus | `lpostcg` |
| `LAH` | left anterior hippocampus (head) | `lmidhc` |
| `LPH` | left posterior hippocampus (body) | `lposthc` |
| `LAIN` | left anterior insula | `lantins` |
| `LPIN` | left posterior insula | `lparins` |
| `LAOF` | left anterior orbitofrontal | `lantofc` |
| `LPOF` | left posterior orbitofrontal | `lpostofc` |
| `LBT` | left basal temporal | `lbasaltemp` |
| `LTP` | left temporal pole | `ltemppole` |

The right-hand column shows how loose the correspondence is: the plan calls *mid* what the recording
calls *anterior* (`LAH` / `lmidhc`), and *parietal insula* what the recording calls *posterior*
(`LPIN` / `lparins`). **The abbreviation names the structure, not the plan's wording** — which is why
a pair is validated against the anatomical labels of the contacts, and not against the name alone.

## Status

The codes above are the ones `seegma.naming.ABBREVIATIONS` holds: adding a code here means
adding it there. They were read off ONE UAB implantation and checked against the anatomical labels of
every contact of that patient: each electrode's labels (amygdala nuclei, hippocampal head or body,
cingulate, insula, fusiform, temporal pole…) matched the abbreviation. That is one subject at one
centre, and it is now what ranks the proposals — so check it on several subjects, and at each
centre: nothing guarantees that a second UAB patient, let alone Grenoble, abbreviates the same way.
A code it does not know costs nothing: that reading simply stops, the plain likeness of the two
names is used instead, and the pair still reaches the window.
