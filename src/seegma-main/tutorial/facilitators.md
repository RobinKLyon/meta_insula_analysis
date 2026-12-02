# sEEGma workshop: facilitators' plan

For Nathan and Flore. Draft of 2026-10-08, moved into the repository on 2026-10-09; the expected
answers of section 7 were checked again that day at commit bfbbaf9. The participants' handout is
[README.md](README.md) in this folder, beside the three scripts of the exercises. The slides, "sEEGma
in practice", stay in the workshop's Drive folder; they are the only material not in the
repository. Participants can read this page too, expected answers included.

## 1. Purpose and format

The workshop lasts half a day (about 3 h 30 with a break) and is meant for a mixed lab of ten to
fifteen people: PhD students, postdocs and engineers, some of whom write Python and MNE every day,
others who mostly run scripts written by others or work in MATLAB. It is not a tour of every
function. Its aim is that people leave knowing how to run the pipeline on their own recordings, why
the main preprocessing defaults are what they are (what is excluded and what a response is measured
against), how to choose a test, its family and its correction for the claim they want to make, and
how to report a problem or propose a function without any patient data leaving the server.

The hands-on parts run on synthetic data only, on the participants' own laptops: a fake patient built
from the smoke-test study of the repository, with a noisy and a dead contact, six movement artefacts
and a discharging contact added for the workshop, and the synthetic cohort of the tutorial for the
statistics. One real recording (a conscious_nap task run on big-volta) is shown on the projector
only. Participants work in pairs, mixing Python levels, while the presenter who is not speaking
circulates.

The slides say plainly that sEEGma is a beta (0.1.0, a pre-release to the lab), list what is not
validated yet, and ask people to check every output by eye, to read the CHANGELOG after each pull,
and to write the seegma commit in their methods. They also present the two ways of using the
preprocessing: the numbered steps, run interactively with their review windows, or the library
functions called from one's own script, which run the same code without cfg.py or paths.

## 2. Schedule

| time | block | who | slides |
| --- | --- | --- | --- |
| 0:00 | Welcome, goals, what a beta means | Nathan | 1-4 |
| 0:10 | Tour: two ways to use it, localisation, the steps, the library | Nathan, Flore | 5-10 |
| 0:30 | Preprocessing choices: exclusion and baselines | Flore (exclusion), Nathan (baselines) | 11-18 |
| 0:45 | Live demo on a conscious_nap run | Flore | 19 |
| 1:00 | Hands-on 1: preprocess a fake patient (40 min) | everyone, in pairs | 20 |
| 1:40 | Break (15 min); install problems are fixed here | | |
| 1:55 | Statistics: claims, families, corrections, models | Nathan | 21-41 |
| 2:20 | Hands-on 2: tests and corrections (35 min) | everyone, in pairs | 42 |
| 2:55 | Coding hygiene, then hands-on 3 (15 min) | Flore, Nathan | 43-47 |
| 3:20 | What is not settled yet; where to go next; feedback form | both | 48-49 |

If the morning runs over, hands-on 3 is the part to shorten: it can be done at home from the
handout. The statistics hands-on should not be cut, because it is where the floor of the sign-flip
test and the choice between FDR and FWE become concrete.

## 3. Preparation timeline

### Two weeks before (D-14)

Fix the date and the room (projector, power strips for fifteen laptops, a network that reaches
gricad). The repository is still private: every participant needs a gricad account and must be added
as a member of lpnc-nfaivre/seegma before the install email goes out, otherwise the clone fails.
Decide whether step05_A (sleep scoring) is shown at all: it was compared with the MATLAB pipeline on
one night only (under 1 % of the epochs differ), and the slides say so; for a task-centred demo it
can simply be left out. Create the
feedback form (questions in section 9) and put its link at the end of the handout.

Prepare the real demo on big-volta. Choose one conscious_nap run whose outputs are representative (a
few bad contacts, some proposed epochs). Use the shared installation of big-volta (`/opt/seegma`,
`conda activate /opt/seegma-env`) rather than a clone of your own: ask Nathan to pull `main` into it
at the workshop commit, check with `git -C /opt/seegma log -1`, and rerun steps 01-06 on that run, so that what is shown matches what participants install. Decide how
the windows of step03 and step06 will be shown: through ssh -X from the presenter's laptop (test it
on the room's network, it can be slow), through a remote desktop, or by showing the saved figures and
tables rather than the live windows. Take screenshots of each window as a fallback. Nothing on screen
may show a name, a hospital identifier (CHU_ID folder names appear in paths and logs) or a date of
birth: use a terminal and a file browser opened inside the BIDS folder, whose labels are sub-XX.

### One week before (D-7)

Send the install email (appendix A). Ask everyone to reply with the last line of the smoke test, so
that failed installs are known before the day. The handout and the scripts come with the clone, in
`tutorial/`; nothing else needs to be downloaded.

### Two days before (D-2)

Run the whole handout on a clean machine of each kind present in the room (macOS, Windows, Linux),
with the current commit, including the review windows of step03 and step06, which the headless check
did not exercise. Fix the handout where it differs. Freeze the commit: ask participants not to pull
on the morning of the workshop, so that everyone runs the same code as the slides and as section 7.
Write that commit into the slides' footer and into the first paragraph of the handout.

### The day before (D-1)

A thirty-minute install clinic for those whose smoke test failed. Put the environment lock files and
a copy of the repository at the workshop commit (which includes `tutorial/`) on a USB key, for anyone
whose network fails.

### On the day (D0)

Arrive thirty minutes early: projector, network, big-volta connection, the demo terminal already in
the BIDS folder. Write the gricad link of `tutorial/` and the gricad issues link on the board.

## 4. Materials

| item | where | status |
| --- | --- | --- |
| Slides "sEEGma in practice" (49 slides, speaker notes on each) | the workshop's Drive folder | draft, to review |
| Participants' handout | [tutorial/README.md](README.md) | draft, to review |
| make_workshop_study.py, ex_baselines.py, ex_stats.py | `tutorial/` | run and checked on 2026-10-09 at bfbbaf9 (macOS, headless) |
| A conscious_nap run processed with the workshop commit | big-volta | to do |
| Screenshots of the demo windows | presenter's laptop | to do |
| Feedback form | to create | to do |
| USB key: lock files, repository at the workshop commit | to prepare | to do |
| gricad accounts and repository membership for every participant | gricad | to do |

## 5. Running the hands-on sessions

Pairs work best when they mix a confident Python user with someone who is not, and when the less
confident person types: the other reads the handout and suggests. Ask pairs to swap after the first
half. Give each pair a way to signal without raising a hand (a red and a green sticky note on the
laptop lid, or a coloured paper cup), so that the two facilitators can see at a glance who is stuck.
Announce the time remaining at the half and five minutes before the end, and close each session with
a five-minute debrief in which two or three pairs say what they found; the debrief is where the point
of the exercise is made, so it should not be skipped to save time.

Each exercise has a fallback for pairs who fall behind: the expected outputs are in section 7, so a
stuck pair can be told the answer and moved to the next question, rather than spending the session
debugging an install. Debugging belongs to the break and to the clinic of the day before.

The problems most likely to occur, from running the exercises: a step that reads the wrong cfg.py (it
must be preprocessing/cfg.py of the repository the step is run from); a step run with a python that
is not the seegma environment (conda activate seegma, and in VS Code the interpreter of that
environment); a script run from outside the clone with a relative path (every command of the handout
is run from the root of the clone); a command pasted with its trailing `# comment` into zsh, which
passes the comment to the script (ex_stats.py ignores it, the other scripts stop with their usage); a
review window that opens behind the editor, so the terminal seems to hang (the step waits until the
window is closed); on a rerun of step03 or step06, a dialog asking whether to mark again, to which
the answer is yes when a setting has changed; and on a machine where no window can be shown, the
earlier decisions are kept silently (section 10).

## 6. What to stress in the talks

For exclusion, the single rule to remember is that a rejection criterion must not see the response.
step06 judges the bipolar broadband signal, where an artefact shows on many channels at once and a
response only on those that respond, and the responsive channels do not vote; the former envelope
rule proposed two thirds of the clean trials on a simulated session, those with the largest
responses (22.7 against 9.7 µV). Channels are marked, never removed, and every exclusion carries its
reason. The fake patient makes the trade-off concrete: one discharging contact costs 33 of 80 epochs
with the defaults, or the contact itself; neither is right in general, and the choice must be made
from the hypothesis, before looking at the results.

For baselines, the points are that pct manufactures responses where the baseline holds few
independent samples (+18.8 % with two samples and no response at all; +1.8 % on a quiet channel of
the fake patient, where db gives -0.09 dB); that db is the safe default and the only valid choice
when conditions come in blocks over a drifting signal; and that for differences between interleaved
conditions the baseline as a covariate (mode log) was worth about 1.7 times as many trials on
conscious_nap, where the slope of the post-stimulus level on the baseline level was 0.10 instead of
the 1 that subtraction assumes. Say that this option is validated on simulations and on that one
dataset only.

For statistics, the three questions (which claim about whom, what can be shuffled, what was tested
many times), the naming of p-values by their correction, the choice between FWE and FDR made before
the results, the floor of 2/2^n with n patients and what Benjamini-Hochberg does to it across
regions, the reading of a cluster as "a region of effect", the use of permutation_cluster_glm rather
than a sign flip for differences between trials, and the report of a null as a bound ("not detected
at this n, with power X").

## 7. Expected answers (checked on 2026-10-09, commit bfbbaf9)

The same values were obtained at 2b6b1a9 on 2026-10-08. The variant `reject_ied = True` was checked
at 2b6b1a9 only.

### Hands-on 1

The whole pipeline runs on the fake patient in about ten seconds without windows. step03 rejects B05
(reason hf noise) and B07 (reason dead), in bad_channels.tsv and the bad-channels file. A06
stands out on the discharge panel with 8.6 discharges per minute, above the threshold of 6.5, but is
not rejected because reject_ied is False by default; A07, its neighbour, has 1.9 per minute; the
other contacts about 0.6 to 1.0 per minute, which are false detections on the synthetic background
and are worth a remark (the detector cannot tell noise from discharges). step02 pairs all 80 trials
with the behaviour.

step06 proposes 33 of the 80 epochs: the six artefact trials (epochs 9, 24, 39, 54, 61, 70, out of
bounds on 83 to 100 % of the voting channels; their reason reads "artefact + ied") and 27 epochs
where the discharges of A06 reach two of the twelve bipolar channels (17 %, above
bad_epochs_ied_share = 0.1). With bad_epochs_ied_share = 0.2, the proposal falls to 10 epochs. With
reject_ied = True (rerun from step03), A06 is rejected and the proposal is again 10 epochs. In an
interactive run, the participant is asked whether to mark the epochs again; the answer must be yes
for the new proposal to be seen.

With baseline_mode = ['db', 'log', 'pct'] and a rerun of step05_B, three epochs files are written.
ex_baselines.py then gives, for the responsive channel A01-A02, +2.92 dB, +66.35 % and a level of
about -108 dB (log has no reference), and for the quiet channel B02-B03, -0.09 dB and +1.83 %: the
pct bias on a channel with no response.

### Hands-on 2

With six patients, the cluster test of patient 0 (200 permutations, smallest possible p_fwe 0.005)
finds A3-A4, A4-A5 and A5-A6, as does the per-channel reading (p_fwe_time then Benjamini-Hochberg);
with ADJACENCY = "none" the same three channels come out, but each is now a claim about that
channel. group_signflip gives for shaft A an estimate of 0.58 dB, p_wald 1.8e-8, p_signflip 0.03125 (its
floor with six patients), p_fdr 0.0625 and p_fwe 0.03125: not significant under FDR, significant
under FWE. Shaft B: p_signflip 0.94. With four patients, shaft A's p_signflip is 0.125, its floor: no
correction can reach 0.05. With ten patients, p_signflip is 0.0020 and shaft A is significant under
either correction. p_wald is small because the mixed model's asymptotics assume many patients; it is
not a valid p-value with six.

## 8. Roles during the hands-on

The presenter of the previous block stays at the front, answers general questions and keeps time;
the other circulates, starting with the pairs that signal red. Both write down the questions that
reveal a gap in the documentation or a confusing message: they are the material for issues after the
workshop.

## 9. Feedback form (questions)

Which part was most useful, and which least? Could you now run the pipeline on one of your recordings
without help (yes, with the documentation, no)? Which baseline would you use for your next analysis,
and why? For your next group analysis, which correction would you use, over which family? What did
you not understand? What is missing from sEEGma for your project? Would you attend a follow-up (on
decoding, connectivity, sleep)? Each question with a free-text answer, and the first two with a
five-point scale as well.

## 10. To settle before the workshop

Five points came up while preparing the exercises. The first, second and fourth were filed as
gricad issue #8 and are settled in the repository; the third and the fifth are still open.

First, step06 run again without a window used to keep the previous decision even when the proposal
had changed (for example after reject_ied = True changed the bad channels: the proposal fell from
33 to 10 epochs, but the 33 were kept). Since commit bfbbaf9, a step06 without a window proposes again from the settings of the run and applies the proposal, the
earlier decision staying beside it under its own number (decision 02 here); the preprocessing README
says so, and tests/test_pipeline_smoke.py reruns this very case. In the workshop, participants with
windows are asked whether to keep the last decision; on big-volta nothing is asked.

Second, docs/analysis/tutorial.py tested detected against missed trials with a sign flip of the
signed per-trial envelope, which inference.md and statistics.md say is no null for a difference
between trials. It now calls permutation_cluster_glm, as the workshop's ex_stats.py does, and still
finds the three planted channels on patient 0 (A3-A4, A4-A5, A5-A6; p_fwe = 0.005, the floor of 200
permutations).

Third, step05_A was compared with the MATLAB pipeline on one night only: present it as agreeing
with MATLAB there, and not yet compared with expert scoring.

Fifth, to check again before the workshop: since 2026-10-13, step03 no longer has `reject_ied`, and
since 2026-11-10 it detects the IEDs of the contacts again by default (`detect_ied_chans`,
`reject_ied_chans`, `ied_chans_rate`), step06 taking that detection over. The workshop study turns
it off (`tests/pipeline_data.py`): step06 detects them itself, on the contacts minus their common
average, brought onto the bipolar channels. The expected answers of
section 7 about the discharges (the rates of A06 and A07 on the contacts, the 33 epochs proposed,
the `reject_ied = True` variant) were obtained with the former detection; the handout now asks for
the bipolar rates of step06 and offers `ied_aied_threshold = 0.9` instead of `reject_ied = True`. Run the
fake patient again and write down the new values.

Fourth, the synthetic study of tests/pipeline_data.py had no artefact and no discharge, so step06
proposed nothing on it. make_study(task=True, artefacts=True) now adds the six movement artefacts
and the discharges of A06 and A07; tutorial/make_workshop_study.py calls it, and the smoke test
checks that step06 proposes the six artefact trials.

## Appendix A. Install email (to send at D-7)

Subject: sEEGma workshop on [date]: please install before coming

Dear all,

The sEEGma workshop takes place on [date] in [room], from [time] to [time]. We will work on synthetic
data on your own laptop, so please install sEEGma beforehand; it takes about twenty minutes, most of
it waiting for conda. You need a gricad account and to have been added to the repository (we have
done it if you replied to the first message; otherwise tell us your gricad login). Then follow
docs/install.md, in short:

```bash
git clone https://gricad-gitlab.univ-grenoble-alpes.fr/lpnc-nfaivre/seegma.git
cd seegma
conda env create -f environments/seegma-<platform>.lock.yml    # win-64, osx-arm64, osx-64 or linux-64
conda activate seegma
pip install -e . --no-deps
pytest -q tests/test_pipeline_smoke.py                           # about a minute
python docs/analysis/tutorial.py                                 # a few seconds
```

Please reply with the last line printed by pytest (for example "15 passed"). If something fails,
send us the error and come to the install session on [date, time, room]. The handout and the scripts
of the exercises come with the clone, in the folder tutorial/ (start with tutorial/README.md).
FreeSurfer is not needed for the workshop.

See you there,

Nathan and Flore
