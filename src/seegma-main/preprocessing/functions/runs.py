"""One recording that fails does not stop the others.

Each step processes every recording the preproc table and cfg.include select, and one of them can
fail - a truncated file, an anatomy file missing, a behavioural file that matches nothing. Without
this, the first failure ended the step, and the recordings after it were never processed: on a sleep
cohort run overnight, a whole night of computing lost to one file. Each recording's work is now
isolated: a failure is logged with its traceback in that recording's log, the step goes on with
the next one, and a summary at the end lists what was processed and what failed. The step then
ends in error (exit status 1), so that a script or a server job running it knows.

    runs = func.Runs('step01', cfg)
    for sub in ...:
        for session in ...:
            for data_file, run in runs.of_session(patients_info, sub, session):
                with runs.recording(sub, session, run, data_file):
                    subject_id, paths, files_names = func.get_sub_session_paths(..., layout)
                    logger = runs.start(sub, subject_id, session, run, paths['log1'])
                    ...
    runs.summary()

Once a recording is done, `runs.track(...)` records what the step did on it in the tracking table
(functions/tracking.py) - which never makes the step fail. At the end, `runs.summary()` writes the
page of each session tracked and the index of the study (functions/recording_report.py), which never
makes it fail either.

A step working in several passes (step01: the decisions of the user for every recording first, then
the copies) opens the same recording once per pass: `runs.recording(..., count=False)` for a pass
that is not the last, so that only the last one counts it as processed, and `runs.resume(log_path)`
to write on in the log `runs.start` began.

Only errors (Exception) are caught. Ctrl+C (KeyboardInterrupt) still stops the step at once, and so
does a SystemExit: what the pipeline raises when the step itself, not one recording, cannot go on.
"""
import logging
from contextlib import contextmanager

from logger_config import (initialise_logger_step, log_warnings, new_console_run,
                           setup_global_exception_handler, setup_logger)
from seegma.io.ondisk import NICE, lower_priority
from .paths import Layout, get_session_runs
from .recording_report import index_path, write_reports
from .tracking import config_snapshot, configs_dir, step_params, table_path, track_run


def _ses(session):
    """'01' for 1, as in the paths of a run (paths.get_sub_session_paths)."""
    try:
        return str(int(session)).zfill(2)
    except (TypeError, ValueError):
        return str(session)


# The steps that process only the runs `--runs` names (config.requested_runs); the others work on
# every run of a session together (step05_B: the sets of a night, written once all its runs are)
STEPS_WITH_RUNS = ('step03', 'step06')


class Runs:
    """The recordings a step processes: their logs, their failures, the summary at the end."""

    def __init__(self, step, cfg):
        from .config import requested_runs
        if step not in STEPS_WITH_RUNS and requested_runs():
            setup_logger(f'main - {step}').warning(
                f'{step} does not take --runs: every run of the selection of cfg.py is processed '
                f'(--runs: {", ".join(STEPS_WITH_RUNS)} only)')
        if cfg is not None:
            log_warnings()      # Python's warnings in the run's log, and once on the console
        if cfg is not None and getattr(cfg, 'n_jobs', None) == NICE:
            # once, before anything is computed: the threads and processes of the step inherit it
            setup_logger(f'main - {step}').info(f"cfg.n_jobs = 'nice': {lower_priority()}, every core taken")
        self.step = step
        self.cfg = cfg
        self.layout = None if cfg is None else Layout.from_cfg(cfg)
        self.processed = []     # labels of the recordings processed
        self.failed = []        # (label, error, log path or None)
        self._log_path = None
        self._console_log = None    # the log of the recording the console shows (start, resume)
        self._config = None     # the name of the configuration saved (tracking.config_snapshot)
        self._tracked = set()   # (sub-XX, session) of the runs tracked: their pages are written at the end

    def of_session(self, patients_info, sub, session):
        """The (data_file, run) of a session (paths.get_session_runs); none, the failure recorded,
        when they cannot be listed (no session folder, nothing readable in it)."""
        try:
            return get_session_runs(patients_info, sub, session, self.layout)
        except Exception as error:
            self._failure(f'{sub} ses-{_ses(session)}', error)
            return []

    @contextmanager
    def recording(self, sub, session, run=None, data_file=None, count=True):
        """The work of one recording (or, with no `run`, of a whole session): its error, if any,
        logged and recorded, and the step goes on. count=False: one pass of a step working in
        several (see the module docstring), whose success is not yet the recording processed."""
        label = f'{sub} ses-{_ses(session)}' + (f' run {run}' if run is not None else '') + \
                (f' ({data_file})' if data_file else '')
        self._log_path = None
        try:
            yield
        except Exception as error:
            self._failure(label, error)
        else:
            if count:
                self.processed.append(label)

    def start(self, sub, subject_id, session, run, log_path):
        """The logger of this recording, writing to `log_path` (where its failure goes too), with
        the header of the step."""
        self._log_path = self._console_log = log_path
        logger = setup_logger(f'main - {self.step}', log_path)
        setup_global_exception_handler(logger)
        initialise_logger_step(logger, self.step, sub, subject_id, session, run, self.cfg)
        return logger

    def resume(self, log_path):
        """The logger of a recording `start` already headed, in an earlier pass of the step."""
        if log_path != self._console_log:   # another recording: its messages shown even if the last one had them
            new_console_run()
            self._console_log = log_path
        self._log_path = log_path
        return setup_logger(f'main - {self.step}', log_path)

    def track(self, sub, subject_id, session, run, data_file, results, *args, restored=None):
        """Record in the tracking table what this step did on this run: the settings of cfg.py it
        depends on, and `results(*args)` - one of the stepNN_results of functions/tracking.py, called
        here so that it, too, cannot make the step fail. Logged in the log `start` began. `restored`:
        the line of a decision of step06 made the last one again, nothing computed: the settings are
        those of its row, not those of cfg.py (tracking.restored_values)."""
        logger = setup_logger(f'main - {self.step} - tracking', self._log_path)
        try:
            values = results(*args) if restored is not None else {**step_params(self.cfg, self.step),
                                                                  **results(*args)}
            if self._config is None and restored is None:   # once per step: the configuration does not change
                self._config = config_snapshot(self.cfg, configs_dir(self.layout))
                logger.info(f'Configuration saved as {self._config} in {configs_dir(self.layout)}', extra={'to_console': False})
        except Exception as error:
            logger.warning(f'Tracking table not updated: what {self.step} did could not be gathered '
                           f'({type(error).__name__}: {error})')
            return
        self._tracked.add((f'sub-{subject_id}', _ses(session)))
        track_run(self._log_path, table_path(self.layout), self.step,
                  # the subject by its number, never its CHU_ID `sub` nor its recording `data_file`
                  # (redaction.py)
                  key={'study': self.cfg.study, 'task': self.cfg.task, 'subject': f'sub-{subject_id}',
                       'session': _ses(session), 'run': run},
                  common={}, values=values,
                  config=self._config, restored=restored)

    def _failure(self, label, error):
        logger = setup_logger(f'main - {self.step} - failure', self._log_path)
        logger.error(f'{label} FAILED, going on with the next recording: {type(error).__name__}: '
                     f'{error}', exc_info=(type(error), error, error.__traceback__))
        self.failed.append((label, f'{type(error).__name__}: {error}', self._log_path))

    def _write_reports(self, logger):
        """The pages of the sessions tracked and the index of the study (recording_report); the
        index's path, or None when nothing was written."""
        if self.layout is None or not self._tracked:
            return None
        from ._cfg_defaults import of_run   # here: the functions package imports this module

        def label(run):
            try:
                return of_run('run_labels', getattr(self.cfg, 'run_labels', {}), run)
            except Exception:
                return ''
        written = write_reports(self.layout, self._tracked, run_label=label, logger=logger)
        return index_path(self.layout) if index_path(self.layout) in written else None

    def summary(self):
        """What was processed and what failed, on the console; SystemExit (status 1) when anything
        failed."""
        logger = setup_logger(f'main - {self.step} - summary')
        report = self._write_reports(logger)
        lines = [f'{self.step}: {len(self.processed)} processed, {len(self.failed)} failed']
        lines += [f'    processed  {label}' for label in self.processed]
        for label, error, log_path in self.failed:
            lines.append(f'    FAILED     {label}: {error}')
            if log_path:
                lines.append(f'               traceback in {log_path}')
        if report:
            lines.append(f'    report     {report}')
        logger.log(logging.ERROR if self.failed else logging.INFO, '\n'.join(lines))
        if self.failed:
            raise SystemExit(f'{self.step}: {len(self.failed)} of '
                             f'{len(self.failed) + len(self.processed)} failed (listed above)')
