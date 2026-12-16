"""Which problems a workflow run must score, as a JSON list for a job matrix.

    python scripts/plan.py board          problems with a new, changed or removed submission
    python scripts/plan.py pr <base sha>  problems whose submissions this pull request changes
    python scripts/plan.py checksums      problems with no data.sha256 for their current prepare.py and split.csv
"""
import hashlib, json, pathlib, subprocess, sys

problems = json.loads(pathlib.Path("problems.json").read_text())
if sys.argv[1] == "board":
    todo = [p for p in problems if subprocess.run(
        [sys.executable, "scripts/score.py", p, "--pending"], capture_output=True, text=True, check=True).stdout.strip() != "0"]
elif sys.argv[1] == "checksums":
    def recorded(p):
        root = pathlib.Path("problems") / p
        version = hashlib.sha256(b"".join((root / f).read_bytes() for f in ("prepare.py", "split.csv") if (root / f).exists())).hexdigest()
        sums = root / "data.sha256"
        return sums.exists() and sums.read_text().splitlines()[0] == f"# prepare {version}"
    todo = [p for p in problems if not recorded(p)]
else:
    changed = subprocess.run(["git", "diff", "--name-only", sys.argv[2], "HEAD", "--", "problems/*/submissions/*"],
                             capture_output=True, text=True, check=True).stdout.split()
    touched = {path.split("/")[1] for path in changed if len(path.split("/")) > 4}
    todo = [p for p in problems if p in touched]
print(json.dumps(todo))
