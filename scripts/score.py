"""Score submissions of a problem.

    python scripts/score.py <problem> <data dir> [submission name ...] [--update]
    python scripts/score.py <problem> --pending

The metrics are in scripts/metrics.py. A submission folder may hold a requirements.txt (pinned
package==version lines, wheels only): it is installed before the run.
With CUREBOARD_SANDBOX=1 (on GitHub), each submission runs in a container with no network that sees
only X_train, y_train, X_test and the feature names (scripts/sandbox.py).

Without names, scores every submission. Prints a Markdown table (for the job summary).
With --update, writes problems/<problem>/leaderboard.json and re-runs only submissions whose
files changed since they were last scored.
"""
import datetime, json, os, pathlib, stat, subprocess, sys, tempfile, time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from metrics import compute  # noqa: E402
from sandbox import Sandbox, check_requirements, check_submission, pip_args  # noqa: E402

TIMEOUT = 45 * 60
# Everything after a bare -- is a submission name, never an option.
argv, rest = (sys.argv[1:sys.argv.index("--")], sys.argv[sys.argv.index("--") + 1:]) if "--" in sys.argv else (sys.argv[1:], [])
options = {a for a in argv if a.startswith("--")}
args = [a for a in argv if not a.startswith("--")] + rest
# --pending: only print how many submissions need scoring (no data needed), for the workflows.
pending_only = "--pending" in options
update = "--update" in options or pending_only
problem = args[0]
data = pathlib.Path(args[1]) if len(args) > 1 else None
root = pathlib.Path("problems") / problem
meta = json.loads((root / "problem.json").read_text())
board_file = root / "leaderboard.json"
board = json.loads(board_file.read_text()) if board_file.exists() else {"problem": problem, "entries": []}
known = {e["submission"]: e for e in board["entries"]}
names = args[2:] if len(args) > 2 else sorted(p.name for p in (root / "submissions").iterdir() if p.is_dir())
y_test = np.load(data / "y_test.npy").astype(np.float64) if not pending_only else None
workdir = tempfile.TemporaryDirectory()
sandbox = Sandbox(workdir.name) if os.environ.get("CUREBOARD_SANDBOX") == "1" and not pending_only else None


def read_predictions(path):
    """The predictions file the run wrote: a plain .npy file of finite numbers, never a link to another file
    (in the sandbox the submission writes it, and a link to y_test.npy would score itself perfect)."""
    try:
        # O_NONBLOCK: a named pipe left in place of the file opens at once (then fails the plain-file check)
        # instead of blocking the whole scoring job.
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        raise ValueError("no predictions written (or not a plain file)")
    with os.fdopen(fd, "rb") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode) or st.st_size > 512 * 1024 * 1024:
            raise ValueError("the predictions are not a plain file under 512 MB")
        try:
            pred = np.load(f, allow_pickle=False)
        except Exception:
            raise ValueError("the predictions are not a readable .npy file")
    if not isinstance(pred, np.ndarray):
        raise ValueError("the predictions must be a single .npy array")
    if not np.issubdtype(pred.dtype, np.number) or not np.isfinite(pred).all():
        raise ValueError("predict() must return finite numbers")
    return pred.astype(np.float64)


def tree(path):
    r = subprocess.run(["git", "rev-parse", f"HEAD:{path}"], capture_output=True, text=True)
    return r.stdout.strip() or None


rows, failed = [], []
for name in names:
    sub = root / "submissions" / name
    if not (sub / "solution.py").exists():
        failed.append((name, "no solution.py"))
        continue
    h = tree(sub)
    if update and h and known.get(name, {}).get("tree") == h:
        continue
    if pending_only:
        rows.append(name)
        continue
    info, why = check_submission(name, sub)
    if why:
        failed.append((name, why))
        continue
    req_lines = []
    if (sub / "requirements.txt").exists():
        req_lines, why = check_requirements(sub / "requirements.txt")
        if why:
            failed.append((name, why))
            continue
    env = None
    if sandbox:
        env, why = sandbox.environment(name, req_lines)
        if why:
            failed.append((name, why))
            continue
    elif req_lines:
        pip = subprocess.run([sys.executable, "-m", "pip", *pip_args(sub / "requirements.txt")],
                             capture_output=True, text=True, timeout=20 * 60)
        if pip.returncode != 0:
            failed.append((name, "requirements.txt: " + (pip.stderr.strip().splitlines() or ["pip failed"])[-1][:300]))
            continue
    with tempfile.TemporaryDirectory() as tmp:
        out = pathlib.Path(tmp) / "pred.npy"
        start = time.time()
        try:
            if sandbox:
                run = sandbox.run(env, sub, data, out, TIMEOUT)
            else:
                run = subprocess.run([sys.executable, "scripts/run.py", str(sub), str(data), str(out)],
                                     timeout=TIMEOUT, capture_output=True, text=True)
        except subprocess.TimeoutExpired:
            failed.append((name, f"longer than {TIMEOUT // 60} minutes"))
            continue
        finally:
            if env:
                sandbox.drop(env)
        if run.returncode != 0:
            failed.append((name, (run.stderr.strip().splitlines() or ["error"])[-1][:300]))
            continue
        try:
            pred = read_predictions(out)
        except ValueError as why:
            failed.append((name, str(why)))
            continue
        seconds = round(time.time() - start)
    try:
        numbers = compute(meta, pred, y_test)
    except ValueError as why:
        failed.append((name, str(why)))
        continue
    main = meta["metric"]["name"]
    entry = {
        "submission": name,
        "author": info["author"],
        "title": info["title"],
        "kind": info["kind"],
        "builds_on": info["builds_on"],
        "score": numbers.pop(main),
        "extra": numbers,
        "seconds": seconds,
        "tree": h,
        "scored": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d"),
    }
    known[name] = entry
    rows.append(entry)

if pending_only:
    present = {p.name for p in (root / "submissions").iterdir() if p.is_dir()}
    print(len(rows) + len(set(known) - present))
    sys.exit(0)

label = meta["metric"]["label"]
print(f"## {meta['title']}\n")
if rows:
    names_extra = list(rows[0]["extra"])
    print(f"| Submission | {label} | " + " | ".join(names_extra) + " | Time |")
    print("|---" * (len(names_extra) + 3) + "|")
    for e in rows:
        print(f"| {e['submission']} | **{e['score']}** | " + " | ".join(str(e["extra"][n]) for n in names_extra) + f" | {e['seconds']} s |")
for name, why in failed:
    print(f"\n**{name} failed:** {why}")

if update:
    present = {p.name for p in (root / "submissions").iterdir() if p.is_dir()}
    entries = [e for n, e in known.items() if n in present]
    entries.sort(key=lambda e: e["score"], reverse=meta["metric"]["better"] == "higher")
    board = {"problem": problem, "metric": meta["metric"], "entries": entries}
    board_file.write_text(json.dumps(board, indent=2) + "\n")
sys.exit(1 if failed else 0)
