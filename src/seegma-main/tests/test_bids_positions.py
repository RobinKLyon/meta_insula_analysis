"""seegma.bids.contact_positions: the contact positions of the anatomy file, in millimetres."""
import pandas as pd
import pytest

pytest.importorskip("mne_bids")
from seegma.bids import contact_positions  # noqa: E402


def test_positions_in_mm_are_read_as_they_are():
    anat = pd.DataFrame({"Contact": ["A1", "A2"], "MNI": ["[-27, -21, -14]", "[0.5, 0.2, 0.1]"]})
    assert contact_positions(["A01", "A02"], anat, "plain") == {
        "A01": [-27.0, -21.0, -14.0], "A02": [0.5, 0.2, 0.1]}


def test_positions_in_metres_stop_the_run():
    # what an anatomy file exported from mne holds: the same contacts, in metres
    anat = pd.DataFrame({"Contact": ["A1", "A2"], "MNI": ["[-0.027, -0.021, -0.014]", "[0.03, 0.01, 0.02]"]})
    with pytest.raises(ValueError, match="metres"):
        contact_positions(["A01", "A02"], anat, "plain")


# The space declared must be the one the anatomy file's column says: VERA's anatomy file gives the
# positions in the patient's own T1 (column MRI), and step04 published them as fsaverage.
from seegma.bids import check_positions_space  # noqa: E402
from seegma.io.tables import position_column, read_anat_table  # noqa: E402


def test_native_positions_are_read_from_the_mri_column():
    anat = pd.DataFrame({"Contact": ["LA1", "LA2"], "MRI": ["[-20, 20, 13]", "[-25, 20, 13]"]})
    assert position_column(anat) == "MRI"
    assert contact_positions(["LA01", "LA02"], anat, "plain")["LA02"] == [-25.0, 20.0, 13.0]


@pytest.mark.parametrize("space, desc", [("fsaverage", ""), ("MNI152NLin2009cAsym", "VERA"), ("ScanRAS", ""),
                                         ("", "")])
def test_native_positions_under_a_template_or_undescribed_stop_the_run(space, desc):
    with pytest.raises(ValueError, match="patient's own T1"):
        check_positions_space("MRI", space, desc)


@pytest.mark.parametrize("space", ["ScanRAS", "ACPC", "Other", ""])
def test_native_positions_in_a_native_space_with_a_description_pass(space):
    check_positions_space("MRI", space, "VERA: scanner coordinates of the pre-implant T1")


@pytest.mark.parametrize("space, ok", [("MNI152NLin2009cAsym", True), ("fsaverage", True), ("Other", True),
                                       ("", True), ("ScanRAS", False), ("ACPC", False)])
def test_template_positions_refuse_a_native_space(space, ok):
    if ok:
        check_positions_space("MNI", space, "")
    else:
        with pytest.raises(ValueError, match="normalised to a template"):
            check_positions_space("MNI", space, "")


def test_an_old_vera_anatomy_file_is_read_as_native(tmp_path):
    # the issue's case: two contacts of an amygdala lead, written by the script before it named its column
    path = tmp_path / "sub_anat.csv"
    header = 'Contact,MNI,ElectrodeName,ElectrodeLabel,MarsAtlasDescription,ROI\n'
    path.write_text(header + 'LA1,"[-20, 20, 13]",9^LA1,Left-Amygdala,,amygdala\n'
                             'LA2,"[-25, 20, 13]",9^LA2,Left-Amygdala,,amygdala\n')
    anat = read_anat_table(str(path))
    assert position_column(anat) == "MRI" and "MNI" not in anat
    with pytest.raises(ValueError, match="names a template"):
        check_positions_space(position_column(anat), "fsaverage", "")
    # another table with ElectrodeName (UAB's, from VERA or from the localisation) is read as its column
    # says: its header cannot tell T1 from template
    for other in ('Contact,MNI,ElectrodeName,ElectrodeLabel,MarsAtlas,MarsAtlasDescription,ROI,Region,edf_channel\n',
                  'Contact,MNI,ElectrodeName,ElectrodeLabel,ROI,Region,THOMAS,FS-thalamus,DKT-voxel,kind\n'):
        n = other.count(',') - 2
        path.write_text(other + 'LA1,"[-20, -5, -18]",LA' + ',' * n + '\n')
        assert position_column(read_anat_table(str(path))) == "MNI"
    # an MNI table without ElectrodeName (IntrAnat, the localisation, a hand-made one) stays MNI
    path.write_text('Contact,MNI\nLA1,"[-20, -5, -18]"\n')
    assert position_column(read_anat_table(str(path))) == "MNI"
