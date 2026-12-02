"""docs/preprocessing/settings.md is the table docs/preprocessing/make_settings.py writes from the
template, the defaults and the code: a setting added, renamed, given another default or read by another
step without the page being written again fails here."""
import importlib.util
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(ROOT, "docs", "preprocessing", "make_settings.py")


def _generator():
    spec = importlib.util.spec_from_file_location("make_settings", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_settings_page_is_the_one_the_generator_writes():
    make = _generator()
    with open(make.PAGE, encoding="utf-8") as f:
        page = f.read()
    assert page == make.render(), (
        "docs/preprocessing/settings.md is behind the template or the code: "
        "run `python docs/preprocessing/make_settings.py` and commit the page")


def test_every_setting_has_a_default_a_reader_and_a_line():
    make = _generator()
    rows = make.rows()
    names = [name for _, _, name, _, _, _ in rows]
    assert len(names) == len(set(names)), "a setting written twice in template_cfg.py"
    for _, _, name, default, steps, line in rows:
        assert default, name
        assert steps, f"{name}: no step reads it"
        assert line, f"{name}: no comment in template_cfg.py to describe it"
        assert len(line) <= make.MAX_LINE + 4, f"{name}: the first sentence of its comment is too long for a table"


def test_the_first_sentence_stops_at_a_full_stop_and_not_at_an_abbreviation():
    make = _generator()
    assert make.first_sentence("rate (Hz) of the copy. None: the rate of the recording") == "rate (Hz) of the copy"
    assert make.first_sentence("a label (e.g. seeg), kept. More") == "a label (e.g. seeg), kept"
    assert make.first_sentence("above 0.5 Hz it is kept") == "above 0.5 Hz it is kept"
