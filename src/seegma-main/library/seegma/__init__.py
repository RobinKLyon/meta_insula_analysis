"""
seegma — reusable analysis tools for intracranial EEG.

Extracted from several sEEG/ECoG projects and reconciled into one version of
each tool. Nothing here knows about any particular study: every function takes
arrays, times and names, and returns arrays or tables.

Subpackages
-----------
``io``          recording formats (EDF, Micromed, BCI2000 via the pipeline), the EDF
                copy, tables; behaviour-to-trigger alignment.
``preprocess``  automatic channel and epoch rejection; band envelopes;
                baselining; IED detection.
``spectral``    Welch spectra, band power, 1/f separation, Morlet TFR.
``connectivity`` seed-to-target spectral connectivity, band-averaged.
``stats``       vectorised per-channel OLS; spatiotemporal cluster/TFCE tests;
                the group test by sign flips of whole patients; mixed models of trials
                with Satterthwaite tests, their calibration and checks; prevalence
                inference; signal injection; multiple comparisons.
``decoding``    shrinkage-LDA decoding, permutation nulls, transfer readouts.
``rsa``         crossnobis RDMs and regression on model RDMs.
``fir``         continuous lagged encoding models and design diagnostics.
``spikes``      MUA threshold crossings, PSTHs, unit-quality metrics.
``sleep``       sleep stages (SleepSEEG on sEEG, YASA on scalp EEG), hypnograms; spindles
                and slow waves, their density per stage, whether stimuli evoke them.
``viz``         time courses, channel-by-time images, correspondence scatters.
``report``      one HTML file per analysis (mne.Report): the tables and figures of a cluster
                test, of the group test, a glass brain; interactive with plotly.
``localisation`` electrode localisation from CT + T1 (FreeSurfer 8): detection,
                shafts, naming, native/MNI labels, QC; the `seegma-localise` command.
``preproc_cli`` the `seegma-preproc` command: the step scripts of preprocessing/ run in
                order (``preproc_web``: the same from a page in the browser).
``chunking``    how a whole recording is cut into chunks that fit in memory.

Modules used mostly by the preprocessing pipeline:

``bids``        writing an iEEG-BIDS dataset, one run at a time, with mne-bids.
``naming``      how a channel is named, and whether a recording and an anatomy
                file name the same electrodes.
``triggers``    triggers read from annotations or stimulus channels, and the
                delays between them.
``log``         reports of what a preprocessing pass did.
``dialogs``     yes/no questions in a window.
``version``     which seegma made an output (version and commit), and a stamp of it on figures.

Subpackages and modules are imported lazily, so ``import seegma`` costs nothing and does
not require the optional dependencies of subpackages you do not use.

Modules log through ``logging.getLogger(__name__)`` and configure no handler: the
application decides where the messages go (the preprocessing pipeline sends them
to each run's log file, see preprocessing/logger_config.py).
"""
import logging

logging.getLogger(__name__).addHandler(logging.NullHandler())

__version__ = "0.4.0"

_SUBPACKAGES = ("io", "preprocess", "spectral", "connectivity", "stats", "decoding",
                "rsa", "fir", "spikes", "viz", "localisation", "chunking",
                "bids", "naming", "triggers", "log", "dialogs", "sleep", "version")


def __getattr__(name):
    if name in _SUBPACKAGES:
        import importlib
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(list(globals()) + list(_SUBPACKAGES))
