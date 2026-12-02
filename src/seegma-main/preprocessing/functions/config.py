"""The configuration of the pipeline: cfg.py, loaded by the step script, then completed.

    load_config     cfg.py (or another file), completed by _cfg_defaults.complete_cfg; what the
                    step script reads, and passes on
    read_config     cfg.py as written, not completed (check_config.py)
    requested_config_path  the file asked for when the step names none: `--config <file>` on the
                    command line, else the environment variable SEEGMA_CFG, else None (cfg.py)
    requested_runs  the runs a step is limited to, `--runs 01,03` on the command line (step06),
                    else None: every run
    STEP_SCRIPTS    the script of each step, in the order of the pipeline
    steps_needed    the steps a configuration calls for (a task runs step02, a recording with
                    sleep step05_A); what `seegma-preproc run --steps all` runs

Several configurations in one checkout (Grenoble and Brno, epochs and continuous): each is a file of
its own, and the step is told which one, without editing it:

    python step02_get_and_analyze_triggers.py --config cfg_brno.py
    $env:SEEGMA_CFG = "cfg_brno.py"     (PowerShell; every step run afterwards in that terminal)

A relative path is looked for from the current folder, then in preprocessing/.

Importing `functions` reads no configuration: a function can be imported, called and tested without
a cfg.py, and the step script says which one it runs with (`cfg = func.load_config()`). The rule
agreed for the pipeline is that only the step scripts read cfg.py and every function takes what it
needs as arguments - the settings that travel together grouped in paths.Layout,
channels.ChannelRules, bids.BidsSettings and triggers.TaskDesign, each built by the step with
`from_cfg(cfg)`. A function has no `cfg` to read: one that tries fails at once, by name.
"""
import importlib
import importlib.util
import os
import sys

from ._cfg_defaults import complete_cfg
from logger_config import set_console_roots


# The environment variable naming the configuration file, when the command line does not
ENV_VAR = 'SEEGMA_CFG'
# preprocessing/, where the step scripts and their cfg.py are: a relative path is looked for there too
_STEPS_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# The script of each step, in the order they run in (tracking.STEPS lists the same names)
STEP_SCRIPTS = {
    'step01': 'step01_clean_and_export_edf.py',
    'step02': 'step02_get_and_analyze_triggers.py',
    'step03': 'step03_check_channels_quality.py',
    'step04': 'step04_create_bids_dataset.py',
    'step05_A': 'step05_A_score_sleep_stages.py',
    'step05_B': 'step05_B_referencing_filtering.py',
    'step06': 'step06_check_epochs_quality.py',
}


def steps_needed(cfg):
    """The steps a loaded configuration calls for, in order: every recording runs step01, step03,
    step04, step05_B and step06; a recording with a task (cfg.has_task) step02 too; a recording
    with sleep (a night, or a task recorded during sleep: cfg.has_sleep) step05_A.

    >>> import types
    >>> steps_needed(types.SimpleNamespace(has_task=True, has_sleep=False))
    ['step01', 'step02', 'step03', 'step04', 'step05_B', 'step06']
    >>> steps_needed(types.SimpleNamespace(has_task=False, has_sleep=True))
    ['step01', 'step03', 'step04', 'step05_A', 'step05_B', 'step06']
    """
    steps = ['step01']
    if cfg.has_task:
        steps.append('step02')
    steps += ['step03', 'step04']
    if cfg.has_sleep:
        steps.append('step05_A')
    return steps + ['step05_B', 'step06']


def requested_config_path(argv=None, environ=None):
    """The configuration file asked for when the step names none: `--config <file>` (or
    `--config=<file>`) in `argv` (sys.argv), else the variable SEEGMA_CFG of `environ` (os.environ),
    else None - the cfg.py of the step's folder. Any other argument is left alone: a Jupyter kernel
    (the VS Code interactive window) has its own.

    >>> requested_config_path(['step02.py', '--config', 'cfg_brno.py'], {})
    'cfg_brno.py'
    >>> requested_config_path(['step02.py'], {'SEEGMA_CFG': 'cfg_night.py'})
    'cfg_night.py'
    >>> requested_config_path(['step02.py'], {}) is None
    True
    """
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    for i, arg in enumerate(argv[1:], start=1):
        if arg == '--config':
            if i + 1 >= len(argv):
                raise SystemExit('--config: give the configuration file after it '
                                 '(--config cfg_brno.py)')
            return argv[i + 1]
        if arg.startswith('--config='):
            return arg.split('=', 1)[1]
    return environ.get(ENV_VAR) or None


def requested_runs(argv=None):
    """The runs a step is limited to: `--runs 01,03` (or `--runs=1,3`) in `argv` (sys.argv), as
    two-digit strings; None, every run, without it or with `--runs all` (what a launch.json asking
    for the runs passes by default). To try settings on one run of a night without running the
    others (step03 and step06, runs.STEPS_WITH_RUNS; the other steps say they do not take it).

    >>> requested_runs(['step06.py', '--config', 'cfg_night.py', '--runs', '1,03'])
    ['01', '03']
    >>> requested_runs(['step06.py']) is None, requested_runs(['step06.py', '--runs', 'all']) is None
    (True, True)
    """
    argv = sys.argv if argv is None else argv
    for i, arg in enumerate(argv[1:], start=1):
        if arg == '--runs' or arg.startswith('--runs='):
            value = arg.split('=', 1)[1] if '=' in arg else (argv[i + 1] if i + 1 < len(argv) else '')
            try:
                runs = parse_runs(value)
            except SystemExit:
                runs = []
            if runs == []:
                raise SystemExit('--runs: give the runs after it, numbers separated by commas (--runs 01,03)')
            return runs
    return None


def parse_runs(value):
    """The runs `value` names - '1,03' -, as two-digit strings; None for 'all', [] for nothing given;
    SystemExit when one is not a number. What `--runs` gives, and the menu of the decisions asks.

    >>> parse_runs('1, 03'), parse_runs('all'), parse_runs(' ')
    (['01', '03'], None, [])
    """
    if value.strip().lower() == 'all':
        return None
    runs = [r.strip() for r in value.split(',') if r.strip()]
    if not all(r.isdigit() for r in runs):
        raise SystemExit(f'{value!r}: give the runs as numbers separated by commas (01,03)')
    return [r.zfill(2) for r in runs]


# The environment variable asking for the menu of the decisions of step06, for a Jupyter kernel (the
# VS Code interactive window), which takes no arguments
DECISIONS_ENV_VAR = 'SEEGMA_STEP06'


def _option(argv, name):
    """The value of `--name value` or `--name=value` in `argv`, None without it."""
    for i, arg in enumerate(argv[1:], start=1):
        if arg == name:
            if i + 1 >= len(argv):
                raise SystemExit(f'{name}: give its value after it')
            return argv[i + 1]
        if arg.startswith(f'{name}='):
            return arg.split('=', 1)[1]
    return None


def requested_decisions(argv=None, environ=None):
    """What step06 is asked of the decisions already taken, instead of judging epochs: `--decisions`
    (or SEEGMA_STEP06=decisions) the menu in the terminal, `--review N` decision N shown, nothing
    written, `--restore N` decision N made the last one again - `--yes`: without asking -, on the session
    `--session 01`. {'action', 'number', 'session', 'yes'}; None when none is asked.

    >>> requested_decisions(['step06.py', '--config', 'c.py'], {}) is None
    True
    >>> requested_decisions(['step06.py', '--decisions'], {})['action']
    'menu'
    >>> requested_decisions(['step06.py'], {'SEEGMA_STEP06': 'decisions'})['action']
    'menu'
    >>> sorted(requested_decisions(['step06.py', '--restore', '2', '--session', '1'], {}).items())
    [('action', 'restore'), ('number', 2), ('session', '01'), ('yes', False)]
    """
    argv = sys.argv if argv is None else argv
    environ = os.environ if environ is None else environ
    review, restore = _option(argv, '--review'), _option(argv, '--restore')
    if review is not None and restore is not None:
        raise SystemExit('--review and --restore: one at a time')
    action, number = 'menu', None
    if review is not None or restore is not None:
        action = 'review' if review is not None else 'restore'
        value = review if review is not None else restore
        if not value.isdigit():
            raise SystemExit(f'--{action} {value}: give the number the list of the decisions shows')
        number = int(value)
    elif '--decisions' not in argv and environ.get(DECISIONS_ENV_VAR) != 'decisions':
        return None
    session = _option(argv, '--session')
    if session is not None and not session.isdigit():
        raise SystemExit(f'--session {session}: give its number (--session 01)')
    return {'action': action, 'number': number, 'session': None if session is None else session.zfill(2),
            'yes': '--yes' in argv}


def _resolve(path):
    """`path` as an absolute path: as given when absolute; else from the current folder, then from
    preprocessing/. FileNotFoundError naming where it was looked for."""
    if os.path.isabs(path):
        candidates = [path]
    else:
        candidates = [os.path.abspath(path), os.path.join(_STEPS_DIR, path)]
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    raise FileNotFoundError(f'No configuration file {path} (looked for: {", ".join(candidates)})')


def load_config(path=None):
    """The configuration, completed (defaults, derived values, checks): the module cfg.py.

    `path` None: the file `--config` or SEEGMA_CFG names (requested_config_path), else the cfg.py
    Python finds first - the one next to the step script, as `import cfg`. A path: that file,
    whatever its name (cfg_brno.py...); it is then also what `import cfg` gives.
    """
    module = read_config(path)
    if not hasattr(module, '_seegma_written'):
        # the settings the file itself sets, before the defaults join them: the snapshot of the
        # configuration tells the two apart (tracking.config_snapshot)
        module._seegma_written = {n for n in vars(module) if not n.startswith('_')}
    complete_cfg(module)
    # the console shows the paths of the study's outputs and recordings relative to these folders
    set_console_roots(getattr(module, 'dest_dir', None), getattr(module, 'data_path', None))
    return module


def read_config(path=None):
    """cfg.py as written, NOT completed - what check_config.py examines. `path` as for load_config."""
    if path is None:
        path = requested_config_path()
    if path is None:
        try:
            module = importlib.import_module('cfg')
        except ModuleNotFoundError as error:
            if error.name != 'cfg':
                raise
            raise ModuleNotFoundError(
                'No cfg.py found: copy preprocessing/template_cfg.py to '
                'preprocessing/cfg.py and fill it in, or give the file: load_config(path)',
                name='cfg') from None
    else:
        path = _resolve(path)
        spec = importlib.util.spec_from_file_location('cfg', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules['cfg'] = module
    return module

