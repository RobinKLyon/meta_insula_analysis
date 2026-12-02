# Third-party code

sEEGma is released under the MIT licence (`LICENSE`, at the root). The files below come from other
projects and keep their own licence. Where each came from, and what was changed, is in
[docs/PROVENANCE.md](../docs/PROVENANCE.md).

| file | from | licence | text |
|---|---|---|---|
| `library/seegma/preprocess/ied_aied.py` | AiED (Dartmouth Epilepsy and Cognition Lab) | MIT | `aied-LICENSE.txt` |
| `library/seegma/preprocess/ied_janca.py` | epycom (Brno) | Apache 2.0 | `epycom-LICENSE.txt` |
| `library/seegma/sleep/sleepseeg.py`, `features.py`, `model.py`, `models/sleepseeg_models.json` | SleepSEEG v2.2 (Nicolás von Ellenrieder, McGill University; [doi:10.5281/zenodo.15065944](https://doi.org/10.5281/zenodo.15065944)) | CC BY 4.0 | `sleepseeg-CC-BY-4.0.txt` |
| `preprocessing/FileReader.py` | BCPy2000 (Jeremy Hill and colleagues) | GPL 3.0 or later | `FileReader-GPL-3.0.txt` |

The sleep scoring of `seegma.sleep` is a translation of SleepSEEG, a MATLAB programme, with its
pretrained models written as JSON. Its author distributes SleepSEEG under the Creative Commons
Attribution 4.0 licence, which allows an adaptation to be distributed on three conditions: the
author is credited, the changes are stated, and the licence is named. `sleepseeg-CC-BY-4.0.txt`
does the three. The four files stay under CC BY 4.0 and are not relicensed under MIT; that licence
is not one of the Open Source Initiative's, although it sets no condition beyond attribution.

The source of `ied_janca.py` states its licence in two ways. The file was taken from release 0.3 of
epycom on PyPI, whose metadata say "BSD 3.0" and whose file header says "(new) BSD", while the
`LICENSE.txt` of the project's repository (github.com/ICRC-BME/epycom) is the Apache License 2.0;
that repository does not hold `janca_detector.py` (read on 2026-11-10). sEEGma follows the
repository's `LICENSE.txt`: the file keeps its copyright notice, lists its changes and comes with the
Apache text. Both licences are permissive and allow this use, but if the BSD statement is the one
that holds, its text has to accompany the file as well. This has not been put to the maintainers of
epycom yet. Their file is itself a translation of the MATLAB detector of Janca and colleagues, whose
terms were not checked.

`FileReader.py` is used only by the preprocessing pipeline, to read BCI2000 `.dat` recordings
(`preprocessing/functions/bci2000.py`, which imports its header parsers). It is not part of the
installable package: `pip install` builds `seegma` from `library/` alone, which is MIT throughout
apart from the files above. The preprocessing pipeline, distributed together with
`FileReader.py`, is a combined work, and its distribution has to meet the conditions of the GPL as
well: the source stays available, and this notice and the licence text stay with it.
