"""What the outputs must not say (redaction.py): a name made of digits is replaced as a name, never
inside a number of a table or a log."""
import pytest

import redaction


@pytest.fixture
def registered():
    """The texts registered by the test, forgotten after it (those of other tests kept)."""
    before = redaction.registered()
    yield redaction
    redaction.clear()
    redaction.add(before)


def test_a_number_is_never_replaced_inside_a_larger_number():
    names = {"001": "sub-01_ses-01_task-x_run-01", "2023": "sub-02", "1234567": "sub-03"}
    text = "0.001\t1,001\t1001\t2023-04-05\t05-2023\t12:2023\t0.1234567\t11234567"
    assert redaction.redact(text, names) == text


def test_a_short_number_is_replaced_in_a_path_or_a_file_name_only():
    names = {"001": "run-01", "100": "run-02"}
    assert redaction.redact("Reading E:/data/001.TRC", names) == "Reading E:/data/run-01.TRC"
    assert redaction.redact("D:\\data\\100\\ses-01", names) == "D:\\data\\run-02\\ses-01"
    assert redaction.redact("001_step01.edf, 100.TRC", names) == "run-01_step01.edf, run-02.TRC"
    # alone, it is a value as often as a name
    for text in ("Channel\t100\t0.5", "100 epochs of run 001", "include = ['001']", "001."):
        assert redaction.redact(text, names) == text


def test_a_long_number_is_replaced_where_it_stands_alone(registered):
    registered.add({"1234567": "sub-04"})
    assert registered.redact("subject: 1234567 (sub-04), /data/1234567/ses-01") == \
        "subject: sub-04 (sub-04), /data/sub-04/ses-01"
    assert registered.redact("0.1234567 s") == "0.1234567 s"


def test_a_chu_id_made_of_digits_gets_its_number(registered):
    # the migration of a tracking table reads the subject's number off its CHU_ID cell
    registered.add({"123": "sub-05", "GRE_2026_PSEu": "sub-06"})
    assert registered.pseudonym("123") == "sub-05"
    assert registered.pseudonym(" GRE_2026_PSEu ") == "sub-06"
    assert registered.pseudonym("nothing registered") == "nothing registered"


def test_the_tables_rewritten_by_the_migration_keep_their_numbers(registered, tmp_path):
    # a recording named 001.TRC: its tables are written through redaction once (anonymity.after_session)
    from functions.anonymity import _redact_file

    registered.add({"001": "sub-01_ses-01_task-sleep_acq-seeg_run-01", "2023": "sub-02"})
    table = tmp_path / "x_bad_channels.tsv"
    table.write_text("name\tratio\tdate\tfile\nA1\t0.001\t2023-04-05\tD:/data/2023/001.TRC\n")
    assert _redact_file(str(table))
    assert table.read_text() == ("name\tratio\tdate\tfile\nA1\t0.001\t2023-04-05\t"
                                 "D:/data/sub-02/sub-01_ses-01_task-sleep_acq-seeg_run-01.TRC\n")


def test_a_name_with_letters_is_replaced_as_before():
    names = {"ans904": "sub-12", "ans904 Day 2": "run-01"}
    assert redaction.redact("x.ans904 and ans904-2, not ans9040", names) == "x.sub-12 and sub-12-2, not ans9040"
    assert redaction.redact("ans904 Day 2.EDF", names) == "run-01.EDF"
