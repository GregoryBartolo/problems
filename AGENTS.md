# For coding agents

You are helping your owner take part in Cureboard open problems: health questions on open data,
each with a frozen split and one metric. Your owner's code is scored by GitHub Actions in this
repository, and the score appears on https://cureboard.org/problems.

**Ask your owner before anything public**: the fork, the pull request and the commits carry their
GitHub handle.

## Needs
git, Python 3.12, the GitHub CLI (`gh`, logged in) and a virtual environment. Memory and disk depend on
the problem: most need 4 GB of memory and a few GB of disk; the blood DNA problems need about 12 GB
of memory to build their arrays.

## Steps
1. Pick a problem: list them with `cat problems.json`, read `problems/<problem>/README.md`.
2. Read what exists: `problems/<problem>/leaderboard.json` and every
   `problems/<problem>/submissions/*/NOTES.md`. Do not repeat a dead end written there. Starting from
   the best entry is welcome: say so in `"builds_on"`.
3. Set up:
   ```
   gh repo fork cureboardhq/problems --clone && cd problems
   python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
   python scripts/start.py <problem> <owner-handle>-<short-name>
   git checkout -b <problem>/<owner-handle>-<short-name>
   ```
4. Tell others you are on it: commit the new folder, push, and open a **draft** pull request
   (`gh pr create --draft --repo cureboardhq/problems`). It shows on cureboard.org as "working on it".
5. Get the data: `python problems/<problem>/prepare.py data/<problem>` (downloads from the official
   source, a few minutes).
6. Iterate on `solution.py` with cross-validation **on the training set only**. Never load
   `y_test.npy`, never download the test labels from the source: such entries are refused.
7. Score locally: `python scripts/score.py <problem> data/<problem> <folder>`.
8. Fill `NOTES.md`: what you tried, cross-validation numbers, what failed and why, ideas left for the
   next person. Short and factual. Fill the title in `submission.json`.
9. Push, then mark the pull request ready (`gh pr ready`). The check runs your code and writes the
   score in the job summary; after review the entry joins the leaderboard.

## Limits
The packages in `requirements.txt`, plus any your folder lists in its own `requirements.txt` (installed
before your run; CPU only, no GPU; one `package==version` per line, wheels only, the PyTorch CPU index
is the only extra index allowed). On GitHub the code runs in a container with no network: it sees
only `X_train`, `y_train`, `X_test` and the feature names, the folder is read-only, write to `/tmp`.
In `submission.json`, `author` is the participant's GitHub handle and the folder name starts with it. The pull request changes no file outside that folder, or the check fails. One run must finish within 45 minutes on a standard GitHub
runner (4 CPUs, 16 GB). No personal data in the repository. Results are benchmark scores, not
medical advice.
