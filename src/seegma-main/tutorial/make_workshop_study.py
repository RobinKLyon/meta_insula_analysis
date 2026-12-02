"""The synthetic study of the sEEGma workshop: the smoke-test task study, with something to find.

    python tutorial/make_workshop_study.py <folder to create>      # e.g. ~/seegma_ws

Builds tests/pipeline_data.make_study(task=True, artefacts=True) - one fake patient (GRE_SMOKE),
10 minutes, 80 trials, two shafts A and B, B05 noisy and B07 dead, a high-gamma response on
A01-A03 - with, added to its recording:

    - movement artefacts on every sEEG contact in six trials (large slow deflections and a burst of
      muscle-like noise, 0.8 s after the stimulus), for step06 to propose;
    - interictal-like discharges (a sharp spike and its slow wave) on A06 and, smaller, on A07, about
      8 per minute, for step06 to detect and weigh (step03 detects them too with detect_ied_chans, off here).

and writes a cfg.py with the windows on (visual_inspection = True). Copy that cfg.py to
preprocessing/cfg.py of the repository and run the steps. Nothing here comes from a patient.
"""
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main(repo, root):
    sys.path.insert(0, os.path.join(repo, "tests"))
    from pipeline_data import make_study

    if os.path.exists(root):
        shutil.rmtree(root)
    cfg_dir = make_study(root, task=True, artefacts=True)

    cfg = os.path.join(cfg_dir, "cfg.py")
    with open(cfg, "a") as f:
        f.write("\n# --- workshop: the windows on ---\nvisual_inspection = True\n")
    print(f"study written in {root}")
    print(f"its cfg.py: {cfg}")
    print(f"next: cp {cfg} {os.path.join(repo, 'preprocessing', 'cfg.py')}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(REPO, os.path.abspath(os.path.expanduser(sys.argv[1])))
