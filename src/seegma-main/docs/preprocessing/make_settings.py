"""Write docs/preprocessing/settings.md: every setting of cfg.py, its default, the steps that read it
and what it is, in one line.

    python docs/preprocessing/make_settings.py            # writes the page
    python docs/preprocessing/make_settings.py --check    # exit status 1 when the page is not up to date

Nothing is written by hand in the page. Each column comes from where the pipeline itself keeps it:

  the settings, their order and their sections   preprocessing/template_cfg.py (its assignments, its
                                                 `#########` and `###` headings)
  the default                                    DEFAULTS and TASK_TUNING_FIELDS of
                                                 preprocessing/functions/_cfg_defaults.py; a setting of
                                                 the template that is in neither has no default
  the steps                                      STEP_PARAMS of functions/tracking.py (the settings the
                                                 results of each step depend on), and the files of
                                                 preprocessing/ that read `cfg.<name>` (the walk of
                                                 functions/check.py's settings_read, file by file)
  the line                                       the first sentence of the comment of the setting in the
                                                 template: to change a line, change that comment

tests/test_settings_doc.py runs `render()` and compares it with the page, so that a setting added,
renamed or given another default without the page being written again fails the suite.
"""
import ast
import importlib.util
import io
import os
import re
import sys
import tokenize
import types

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PIPELINE = os.path.join(ROOT, 'preprocessing')
TEMPLATE = os.path.join(PIPELINE, 'template_cfg.py')
DEFAULTS_FILE = os.path.join(PIPELINE, 'functions', '_cfg_defaults.py')
TRACKING_FILE = os.path.join(PIPELINE, 'functions', 'tracking.py')
PAGE = os.path.join(HERE, 'settings.md')

STEPS = ('01', '02', '03', '04', '05_A', '05_B', '06')
# The files of functions/ whose `cfg.<name>` are read for ONE step (its settings object, built from the
# cfg when the step starts). The files every step shares (config.py, runs.py, tracking.py, check.py,
# _cfg_defaults.py, which reads every setting to check it) say nothing of who reads a setting.
MODULE_STEPS = {
    'step01.py': ('01',), 'cleaning.py': ('01',), 'bci2000.py': ('01',), 'electrode_matching.py': ('01',),
    'channels.py': ('01',),
    'triggers.py': ('02',), 'behavior.py': ('02',), 'trigger_alignment.py': ('02',),
    'channel_quality.py': ('03',),
    'bids.py': ('04',), 'anatomy.py': ('04',),
    'sleep_scoring.py': ('05_A',),
    'step05_B.py': ('05_B',), 'epochs.py': ('05_B',), 'night_baseline.py': ('05_B',),
    'step06.py': ('06',), 'epochs_quality.py': ('06',), 'night_quality.py': ('06',), 'decisions.py': ('06',),
    # the IED detector is built from the cfg for step03 and for step06: counted only for a setting
    # STEP_PARAMS gives to no step (n_jobs), the others being told apart there (force_ied_epochs: step06)
    'ied_detection.py': ('03', '06'),
}
# What paths.py reads places the files of every step; the step scripts all read the selection
EVERY_STEP = ('paths.py',)
# Read only when the configuration is loaded (_cfg_defaults.py), for the steps named: the Neuralynx
# settings register the reader of the recordings (step01 copies them, step04 reads their header);
# sleep_task makes cfg.has_sleep, which the three steps that read the sleep stages ask
AT_LOAD = {'neuralynx_exclude': ('01', '04'), 'neuralynx_min_run_s': ('01', '04'),
           'sleep_task': ('05_A', '05_B', '06')}
# A default the pipeline derives when the setting is left out (fill_defaults), checked in derived_defaults()
DERIVED = {
    'visual_inspection': 'True with a task, False without',
    'baseline': "none with a task (required); `'last_wake'` without",
}
MAX_DEFAULT = 60        # characters of a default shown; a longer one is cut (the template has it whole)
MAX_LINE = 220          # characters of the line of a setting: a first sentence longer than this is cut


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _literal(path, name):
    """The value of the top-level assignment `name = <literal>` of a file, without importing it."""
    with open(path, encoding='utf-8') as f:
        tree = ast.parse(f.read(), path)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f'{name} is not assigned in {path}')


def cfg_reads(path):
    """The settings a file reads as `cfg.X`, getattr(cfg, 'X') or hasattr(cfg, 'X')."""
    with open(path, encoding='utf-8') as f:
        tree = ast.parse(f.read(), path)
    read = set()
    for node in ast.walk(tree):
        if (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'cfg'
                and isinstance(node.ctx, ast.Load)):
            read.add(node.attr)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
              and node.func.id in ('getattr', 'hasattr') and len(node.args) >= 2
              and isinstance(node.args[0], ast.Name) and node.args[0].id == 'cfg'
              and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str)):
            read.add(node.args[1].value)
    return read


def steps_of():
    """{setting: steps, in the order of the pipeline}, 'all' for a setting every step reads."""
    step_params = _literal(TRACKING_FILE, 'STEP_PARAMS')
    tracked = {name for names in step_params.values() for name in names}
    steps = {}
    for step, names in step_params.items():
        for name in names:
            steps.setdefault(name, set()).add(step.replace('step', ''))
    for file, of in MODULE_STEPS.items():
        for name in cfg_reads(os.path.join(PIPELINE, 'functions', file)):
            if len(of) == 1 or name not in tracked:
                steps.setdefault(name, set()).update(of)
    at_load = cfg_reads(DEFAULTS_FILE)
    for name, of in AT_LOAD.items():
        if name not in at_load:
            raise SystemExit(f'{name}: no longer read by {os.path.basename(DEFAULTS_FILE)} (AT_LOAD)')
        steps.setdefault(name, set()).update(of)
    everywhere = set()
    for file in EVERY_STEP:
        everywhere |= cfg_reads(os.path.join(PIPELINE, 'functions', file))
    scripts = [f for f in sorted(os.listdir(PIPELINE)) if re.match(r'step\d\d', f) and f.endswith('.py')]
    everywhere |= set.intersection(*(cfg_reads(os.path.join(PIPELINE, f)) for f in scripts))
    out = {name: [s for s in STEPS if s in found] for name, found in steps.items()}
    out.update({name: 'all' for name in everywhere})
    return out


def template_settings():
    """[(section, name, comment)] of the template, in its order. `section`: the last `#########`
    heading, with the last `###` one under it. `comment`: the comment on the line of the assignment
    and the indented comment lines after it; without one, the comment lines just above it."""
    with open(TEMPLATE, encoding='utf-8') as f:
        source = f.read()
    lines = source.split('\n')
    comments = {}                                   # {line number: (column, text)}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT:
            comments[token.start[0]] = (token.start[1], token.string.lstrip('#').strip())
    code = {n.lineno: n for n in ast.parse(source).body}
    headings = {}                                   # {line number: (level, title)}
    for number, (column, _) in comments.items():
        raw = lines[number - 1].strip()
        if column == 0 and re.match(r'#{6,}\s*\S', raw):
            headings[number] = (1, re.sub(r'#+\s*$', '', raw.lstrip('#')).strip())
        elif column == 0 and raw.startswith('### '):
            headings[number] = (2, raw[4:].split(':')[0].split('(')[0].strip())
    out, section, sub = [], '', ''
    for number in range(1, len(lines) + 1):
        if number in headings:
            level, title = headings[number]
            section, sub = (title, '') if level == 1 else (section, title)
        node = code.get(number)
        if not isinstance(node, ast.Assign) or not isinstance(node.targets[0], ast.Name):
            continue
        text = [comments[node.end_lineno][1]] if node.end_lineno in comments else []
        following = node.end_lineno + 1             # the indented comment lines that continue it
        while following in comments and comments[following][0] > 0 and following not in code:
            text.append(comments[following][1])
            following += 1
        if not text:                                # none on its line: the comment lines just above
            above = number - 1
            while above in comments and comments[above][0] == 0 and above not in headings \
                    and lines[above - 1].strip().startswith('#'):
                text.insert(0, comments[above][1])
                above -= 1
        out.append((section, sub, node.targets[0].id, ' '.join(text)))
    return out


def first_sentence(comment):
    """The first sentence of a comment: up to the first full stop that ends one (not that of 'e.g.' or of
    a number), cut at MAX_LINE characters."""
    comment = re.sub(r'\s+', ' ', comment).strip()
    match = re.search(r'(?<![eE]\.g)(?<![iI]\.e)(?<!\d)\.(?=\s|$)', comment)
    sentence = comment[:match.start()] if match else comment.rstrip('.')
    if len(sentence) > MAX_LINE:
        sentence = sentence[:MAX_LINE].rsplit(' ', 1)[0] + ' ...'
    return sentence


def derived_defaults(defaults):
    """DERIVED, once fill_defaults has confirmed each: what a cfg with and without a task gets for a
    setting it leaves out."""
    def filled(**written):
        cfg = types.SimpleNamespace(**written)
        defaults.fill_defaults(cfg)
        return cfg
    task, night = filled(original_mapping={1: 'stim'}, trig_epochs=['stim']), filled()
    assert task.visual_inspection is True and night.visual_inspection is False, 'visual_inspection'
    assert not hasattr(task, 'baseline') and night.baseline == 'last_wake', 'baseline'
    return DERIVED


def _escaped(text):
    """A line of plain text as a cell of a Markdown table: what Markdown would read as markup (a `<tag>`,
    the `*` of a file pattern, a name starting with `_`, the `|` of the table) is escaped."""
    return re.sub(r'(?<![A-Za-z0-9])_', r'\\_', re.sub(r'([|<>*~])', r'\\\1', text))


def _shown(value):
    text = repr(value)
    return f'`{text}`' if len(text) <= MAX_DEFAULT else f'`{text[:MAX_DEFAULT].rstrip()} ...`'


def rows():
    """[(section, sub-section, name, default, steps, line)] of every setting of the template."""
    defaults = _load(DEFAULTS_FILE, '_cfg_defaults_for_settings_page')
    derived = derived_defaults(defaults)
    steps = steps_of()
    out, unread = [], []
    for section, sub, name, comment in template_settings():
        if name in defaults.DEFAULTS:
            default = _shown(defaults.DEFAULTS[name])
        elif name in defaults.TASK_TUNING_FIELDS:
            default = 'none: required with a task'
        elif name in derived:
            default = derived[name]
        else:
            default = 'none: required'
        if name not in steps:
            unread.append(name)
        read = steps.get(name, [])
        out.append((section, sub, name, default, read if read == 'all' else ', '.join(read),
                    _escaped(first_sentence(comment))))
    missing = sorted((set(defaults.DEFAULTS) | set(defaults.TASK_TUNING_FIELDS)) - {r[2] for r in out})
    if missing:
        raise SystemExit(f'settings with a default that template_cfg.py does not write: {missing}')
    if unread:
        raise SystemExit(f'settings of template_cfg.py no step is found to read: {unread} - a file of '
                         f'functions/ to add to MODULE_STEPS, or a setting to remove from the template')
    return out


def render():
    """The page, as text."""
    out = ['# The settings of cfg.py', '',
           '<!-- Written by docs/preprocessing/make_settings.py from preprocessing/template_cfg.py and',
           '     preprocessing/functions/: do not edit, run the script again. -->', '',
           'Every setting a `cfg.py` may write, in the order of',
           '[`preprocessing/template_cfg.py`](../../preprocessing/template_cfg.py): its default (what a',
           '`cfg.py` that leaves it out gets), the steps that read it and what it is. What a step does with a',
           'setting is in its section of the [guide](README.md), how in',
           '[technical_details.md](technical_details.md); the values of the methods, which no `cfg.py` sets,',
           'are in [constants.md](constants.md). `check_config.py` reports a setting of a `cfg.py` that is not',
           'in this table: no step reads it.', '']
    place = None
    for section, sub, name, default, steps, line in rows():
        if (section, sub) != place:
            if place is None or section != place[0]:
                out += ['', f'## {section.capitalize()}']
            if sub:
                out += ['', f'### {sub[0].upper()}{sub[1:]}']
            out += ['', '| setting | default | read by | what it is |', '|---|---|---|---|']
            place = (section, sub)
        out.append(f'| `{name}` | {default} | {steps} | {line} |')
    return '\n'.join(out).replace('\n\n\n', '\n\n') + '\n'


if __name__ == '__main__':
    page = render()
    if '--check' in sys.argv[1:]:
        with open(PAGE, encoding='utf-8') as f:
            sys.exit(0 if f.read() == page else f'{PAGE} is not up to date: run {os.path.relpath(__file__, ROOT)}')
    with open(PAGE, 'w', encoding='utf-8') as f:
        f.write(page)
    print(f'{PAGE}: {page.count(chr(10) + "| `")} settings')
