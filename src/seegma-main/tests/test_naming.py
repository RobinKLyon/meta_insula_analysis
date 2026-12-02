"""Channel-name normalisation (seegma.naming) over real montage names: a name normalised twice is
the name normalised once, and the electrode of a contact is read back as written.
"""
import pytest

from seegma.naming import electrode_key, normalise_channel_name, rename_channels

# Names seen in Grenoble Micromed recordings (conscious_nap, pink_absence, the templates)
GRENOBLE = ["o'1-G2", "b'1-G2", "m1-G2", "oeg1-G2", "eogD-G2", "cz-G2", "fz-G2", "pz-G2",
            "MKR1+-MKR1-", "ECG1", "ECGD", "a12", "ab12", "abc1", "etp10", "delg1", "OR'12-G2",
            "MG-G2", "MD-G2", "....."]
PLAIN = ["PUL6", "PUL06", "LA1", "A10", "l1_1", "l4_12", "L101", "TRIG", "B'3"]


def _normalise(name, convention):
    try:
        return normalise_channel_name(name, convention)
    except ValueError:
        return name                      # kept as it is, as rename_channels does


@pytest.mark.parametrize("convention, names", [("grenoble", GRENOBLE), ("plain", PLAIN)])
def test_normalising_twice_changes_nothing(convention, names):
    for name in names:
        once = _normalise(name, convention)
        if once is None:
            continue
        assert _normalise(once, convention) == once, name


def test_a_name_with_no_contact_number_is_not_given_one():
    # MG-G2 used to become m0g, then m00g on the EDF copy, which step03 refused for ever
    for name in ("MG-G2", "MD-G2"):
        with pytest.raises(ValueError, match="no contact number"):
            normalise_channel_name(name, "grenoble")
    assert rename_channels({"ch_names": ["MG-G2", "o'1-G2"]}, "grenoble")["ch_names"] == ["MG-G2", "op01"]


def test_a_declared_channel_only_loses_its_reference():
    # a channel of cfg.dict_chans / cfg.stim_chans is not a contact: no contact rule applies to it
    names = ["MG-G2", "o'1-G2", "eogD-G2", "ECG1", "MKR1+-MKR1-"]
    declared = ["MG-G2", "eogD-G2", "ECG1", "MKR1+-MKR1-"]
    assert rename_channels({"ch_names": names}, "grenoble", declared=declared)["ch_names"] ==         ["MG", "op01", "eogD", "ECG1", "MKR1+"]
    # 'plain' used to pad a declared ECG1 into ECG01, as if it were a contact
    assert rename_channels({"ch_names": ["ECG1", "PUL6"]}, "plain", declared=["ECG1"])["ch_names"] ==         ["ECG1", "PUL06"]


def test_electrode_key_of_underscored_and_three_digit_names():
    assert electrode_key("l1_1", "plain") == ("L1_", 1)
    assert electrode_key("l4_12", "plain") == ("L4_", 12)
    assert electrode_key("L101", "plain") == ("L", 101)
    assert electrode_key("o'1-G2", "grenoble") == ("OP", 1)
    assert electrode_key("eogD-G2", "grenoble") == ("EOGD", None)
    # read back from its own output: the same key
    for name in PLAIN:
        key = electrode_key(name, "plain")
        assert electrode_key(f"{key[0]}{key[1] if key[1] is not None else ''}", "plain") == key
