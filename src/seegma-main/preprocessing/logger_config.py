"""Logging for the pipeline: one log file per (subject, session, run) and step, plus the console.

    setup_logger                     a logger writing to a run's log file and to the console
    setup_global_exception_handler   uncaught exceptions end up in that log file too
    initialise_logger_step           the header each step writes for each run it processes
    initialise_logger                the header of a script that is not per run (create_anatomy_file_from_vera)

The log file gets every message with its time, logger and level. The console gets the message
alone (WARNING: or ERROR: before it), each message once per run, the paths under cfg.dest_dir and
cfg.data_path shortened (set_console_roots), and no traceback when the log file has it.

`extra={'to_console': False}` keeps a message in the log file only; `extra={'to_file': False}`
keeps it on the console only (the one-line run header).

The log files are outputs: what they write goes through redaction.redact, so that the CHU_ID of a
subject and the names of its files (a path, a message of mne) are written under their pseudonym
(sub-12). The console shows them as they are.
"""
import os
import re
import sys
import logging
import warnings
from logging.handlers import RotatingFileHandler
import mne

from redaction import redact


class RedactingFormatter(logging.Formatter):
    """A formatter writing every line, its traceback included, through redaction.redact. A Python
    warning (log_warnings) gets where it was raised added."""

    def format(self, record):
        text = super().format(record)
        source = getattr(record, 'warning_source', None)
        if source:
            text += f' ({source})'
        return redact(text)


# ---- the console ---------------------------------------------------------------------------------

_ROOTS = []     # (compiled pattern, folder name) of the folders set_console_roots shortens
_SHOWN = set()  # (level, message) already on the console since the last run header


def set_console_roots(*folders):
    """Show the paths under `folders` (cfg.dest_dir, cfg.data_path) relative to them on the
    console; the folder itself is shown by its name. The log files keep the paths whole.

    >>> set_console_roots('/data/study/out')
    >>> short_paths('Written: /data/study/out/sub-01/x.tsv in /data/study/out')
    'Written: sub-01/x.tsv in out'
    >>> set_console_roots()
    """
    _ROOTS.clear()
    roots = set()
    for folder in folders:
        if folder:
            roots.add(os.path.normpath(os.path.abspath(str(folder))))
            roots.add(os.path.normpath(os.path.realpath(str(folder))))
    for root in sorted(roots, key=len, reverse=True):
        parts = [re.escape(p) for p in re.split(r'[\\/]', root)]
        # the folder, then a separator (a path under it) or the end of the path
        _ROOTS.append((re.compile(r'[\\/]'.join(parts) + r'(?:[\\/]|(?=[\s\'",;:)\]}]|$))'),
                       os.path.basename(root)))


def short_paths(text):
    """`text` with the paths under the folders of set_console_roots made relative to them."""
    for pattern, name in _ROOTS:
        text = pattern.sub(lambda m: '' if m.group(0)[-1] in '\\/' else name, text)
    return text


def new_console_run():
    """Show again on the console what was shown for the run before (a run header starts)."""
    _SHOWN.clear()


class ConsoleFilter(logging.Filter):
    """Lets a record reach the console unless it was logged with extra={'to_console': False}, or
    the same message was shown since the last run header."""

    def __init__(self, default_to_console=True):
        super().__init__()
        self.default_to_console = default_to_console

    def filter(self, record):
        if not getattr(record, 'to_console', self.default_to_console):
            return False
        key = (record.levelno, record.getMessage())
        if key in _SHOWN:
            return False
        _SHOWN.add(key)
        return True


class ConsoleFormatter(logging.Formatter):
    """The message alone, WARNING: or ERROR: before it, its paths shortened (short_paths). With a
    log file (`log_path`), a traceback is left to the file and the console says where it is."""

    def __init__(self, log_path=None):
        super().__init__('%(message)s')
        self.log_path = log_path

    def format(self, record):
        text = record.getMessage()
        if record.levelno >= logging.WARNING:
            text = f'{record.levelname}: {text}'
        if record.exc_info:
            if self.log_path:
                text += f' (traceback in {self.log_path})'
            else:
                text += '\n' + self.formatException(record.exc_info)
        return short_paths(text)


def _console_handler(log_path, default_to_console=True):
    handler = logging.StreamHandler()
    handler.setLevel(logging.INFO)
    handler.setFormatter(ConsoleFormatter(log_path))
    handler.addFilter(ConsoleFilter(default_to_console=default_to_console))
    return handler


def _log_warning(message, category, filename, lineno, file=None, line=None):
    """warnings.showwarning of the steps: the warning goes to the run's log, where it was raised
    included, and to the console as its message alone. mne logs its own warnings a second time
    (mne.utils.warn); the console shows them once (ConsoleFilter)."""
    logging.getLogger('py.warnings').warning(
        str(message), extra={'warning_source': f'{category.__name__}, {filename}:{lineno}'})


def log_warnings():
    """Send Python's warnings to the logs (_log_warning) rather than straight to the terminal.
    Called by the steps (functions.runs.Runs), not on import: tests record warnings themselves."""
    warnings.showwarning = _log_warning


def setup_global_exception_handler(logger):
    """Set up a global exception handler to log uncaught exceptions.

    One exception is demoted to a note rather than logged as an error: when the browser window used
    to mark the bad channels is closed, mne-qt-browser's background loading thread can finish after
    the figure has released its state, and raises "'LoadThread' object has no attribute 'mne'". It is
    a race inside that library (0.7.x), it happens AFTER the marking has been saved, and the pipeline
    carries on - logging it as an error, with a traceback, only sends the reader chasing a problem
    that is not one. Anything else is reported in full.
    """
    def _is_browser_shutdown_race(exc_type, exc_value, exc_traceback):
        if exc_type is not AttributeError or "'LoadThread'" not in str(exc_value):
            return False
        tb = exc_traceback
        while tb is not None:                       # raised from inside mne_qt_browser?
            if 'mne_qt_browser' in (tb.tb_frame.f_code.co_filename or ''):
                return True
            tb = tb.tb_next
        return False

    def handle_exception(exc_type, exc_value, exc_traceback):
        if _is_browser_shutdown_race(exc_type, exc_value, exc_traceback):
            logger.info(f'Ignored a known mne-qt-browser race on window close ({exc_value}): the '
                        f'bad channels were saved before it, nothing to do')
            return
        logger.error(f"Uncaught exception: {exc_value}", exc_info=(exc_type, exc_value, exc_traceback))
    sys.excepthook = handle_exception

    # Run cell by cell in VS Code (the Interactive window, IPython), an error never reaches
    # sys.excepthook: IPython shows it itself. It is logged there too, then shown as usual.
    try:
        ipython = get_ipython()             # noqa: F821 - defined only inside IPython
    except NameError:
        return

    def handle_in_ipython(shell, exc_type, exc_value, exc_traceback, tb_offset=None):
        handle_exception(exc_type, exc_value, exc_traceback)
        shell.showtraceback((exc_type, exc_value, exc_traceback), tb_offset=tb_offset)

    ipython.set_custom_exc((Exception,), handle_in_ipython)


# ONE file handler per log file, shared by every logger writing to it: a handler per logger and per
# call meant dozens of handles open on the same file, which the rotation (RotatingFileHandler) cannot
# rename on Windows, and which were never closed. When the log of another run starts, the handlers of
# the previous ones are closed (a FileHandler reopens its file by itself if it is written to again).
_FILE_HANDLERS = {}


def _file_handler(log_path, formatter):
    """The handler of `log_path`, created on first use; the handlers of other files closed."""
    key = os.path.normcase(os.path.abspath(log_path))
    handler = _FILE_HANDLERS.get(key)
    if handler is None:
        for other in _FILE_HANDLERS.values():
            other.close()
        _FILE_HANDLERS.clear()
        # rotating, so a long sleep night cannot fill the disk with its log: 3 files of 1 MB at most
        handler = RotatingFileHandler(log_path, maxBytes=1024 * 1024, backupCount=3)
        handler.setFormatter(formatter)
        handler.addFilter(lambda record: getattr(record, 'to_file', True))
        _FILE_HANDLERS[key] = handler
    return handler


def setup_logger(context, log_path=None, default_to_console=True):
    """Logger writing to `log_path` and to the console.

    log_path=None means CONSOLE ONLY, no file created. Used for the few messages emitted before the
    per-run log file is known (paths.load_patient_info), so that running a step never drops a log file
    next to the scripts: every message belonging to a (subject, session, run) goes to that run's own
    log under derivatives/ (paths['log1'] ... paths['log4']).

    mne's own messages are forwarded to the same file; at the console only its warnings appear.
    """
    logger = logging.getLogger(f'{context}')
    logger.setLevel(logging.DEBUG)
    for handler in logger.handlers[:]:          # a logger asked for again is not given two handlers
        logger.removeHandler(handler)
        if handler not in _FILE_HANDLERS.values():  # a shared file handler stays open for the others
            handler.close()

    formatter = RedactingFormatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                                   datefmt='%Y-%m-%d %H:%M:%S')
    handler = None
    if log_path is not None:
        handler = _file_handler(log_path, formatter)
        logger.addHandler(handler)

    console_handler = _console_handler(log_path, default_to_console)
    logger.addHandler(console_handler)

    # The library's messages (seegma.*) go to the same file and console as this logger's: the
    # functions moved from functions/ into seegma log there, without a log_path of their own -
    # and so do the pipeline modules called through the library without one (preproc.*: the BCI2000
    # reader, registered with seegma.io.formats), and Python's warnings (py.warnings, log_warnings).
    # Only rerouted when a file is given, so that a console-only logger (load_patient_info) does not
    # detach them from the run's log.
    if handler is not None:
        for name in ('seegma', 'preproc', 'py.warnings'):
            routed = logging.getLogger(name)
            routed.setLevel(logging.DEBUG)
            routed.propagate = False
            for hdlr in routed.handlers[:]:
                routed.removeHandler(hdlr)
                if hdlr not in _FILE_HANDLERS.values():
                    hdlr.close()
            routed.addHandler(handler)
            routed.addHandler(console_handler)

    # mne's messages go to the same file, all of them (INFO: what it read, filtered, wrote); at the
    # console its own handler is replaced by one that lets only its warnings through, so that a
    # recording mne complains about is seen without its hundreds of lines of progress
    mne.set_log_level('INFO')
    mne_logger = logging.getLogger('mne')
    mne_logger.setLevel(logging.INFO)
    for hdlr in mne_logger.handlers[:]:
        mne_logger.removeHandler(hdlr)
    if handler is not None:
        mne_logger.addHandler(handler)
    mne_console = _console_handler(log_path)
    mne_console.setLevel(logging.WARNING)
    mne_logger.addHandler(mne_console)
    return logger


def initialise_logger(logger, cfg):
    """Header of a script that runs once for the whole dataset rather than per run
    (create_anatomy_file_from_vera.py): paths, task, and which subjects and sessions are included or excluded,
    from the configuration `cfg` (functions.load_config).
    """
    lines = [
        '_' * 90,
        f'task: {cfg.task}' if cfg.has_task else 'no task (no trigger configured)',
        f'data_path = {cfg.data_path}',
        f'dest_dir = {cfg.dest_dir}',
        f'pipeline = {cfg.pipeline}',
        f'study: {cfg.study}   |   task: {cfg.task}   |   acquisition: {cfg.acq}',
        f'include subjects / session: {cfg.include}',
        f'exclude subjects / session: {cfg.exclude}',
        f'electrode_manufacturer: {cfg.electrode_manufacturer}   |   line_freq: {cfg.line_freq}',
        f'configuration: {getattr(cfg, "__file__", "?")}',
    ]
    logger.info('\n'.join(lines))


def initialise_logger_step(logger, step, sub, subject_id, session, run, cfg):
    """Header each step writes for each (subject, session, run) it processes, from the configuration
    `cfg` (functions.load_config).

    `step` is the step name to display ('step01', 'step02', ...), which is why this is one function
    for all of them rather than one per step.
    """
    from functions._cfg_defaults import of_run   # here: the functions package imports this module
    label = of_run('run_labels', cfg.run_labels, run)
    lines = [
        '_' * 90,
        f'step: {step}',
        f'task: {cfg.task}' if cfg.has_task else 'no task (no trigger configured)',
        # the number only: the CHU_ID `sub` stays out of the outputs (redaction.py)
        f'subject: sub-{subject_id}   |   session: {session}   |   run: {run}'
        + (f' ({label})' if label else ''),
        f'study: {cfg.study}   |   task: {cfg.task}   |   acquisition: {cfg.acq}',
        f'electrode_manufacturer: {cfg.electrode_manufacturer}   |   line_freq: {cfg.line_freq}',
        f'configuration: {getattr(cfg, "__file__", "?")}',
    ]
    new_console_run()
    logger.info('\n'.join(lines), extra={'to_console': False})
    logger.info(f'\n== {step}: sub-{subject_id}, session {session}, run {run}'
                + (f' ({label})' if label else '') + ' ==', extra={'to_file': False})
