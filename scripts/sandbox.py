"""Checks and isolation for submissions, used by score.py.

On GitHub (CUREBOARD_SANDBOX=1) each submission runs in its own container: no network, read-only
code and data, only the files predict() needs (never y_test), its own Python environment. Locally
score.py runs the submission as a plain process, as before.
"""
import json, os, pathlib, re, shutil, subprocess, unicodedata, uuid

IMAGE = "python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016"
NAME = re.compile(r"[a-z0-9][a-z0-9-]{1,60}")
HANDLE = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,38}")
BASELINE = "cureboard-baseline"
MAINTAINER = "cureboardhq"
# The files run.py reads. y_test.npy is never given to a submission.
INPUTS = ("X_train.npy", "y_train.npy", "X_test.npy", "features.txt", "probes.txt", "groups_train.npy", "groups_test.npy")
# A requirements.txt holds pinned packages (name==version), and may add the PyTorch CPU index.
PINNED = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?==[A-Za-z0-9.+!_-]+")
INDEXES = {"--extra-index-url https://download.pytorch.org/whl/cpu"}


def check_submission(name, sub):
    """The submission.json fields, cleaned, or a reason to refuse the submission."""
    if not NAME.fullmatch(name):
        return None, "folder name: lowercase letters, digits and dashes only (like julie-gbm)"
    try:
        info = json.loads((sub / "submission.json").read_text()) if (sub / "submission.json").exists() else {}
    except ValueError:
        return None, "submission.json is not valid JSON"
    if not isinstance(info, dict) or not all(isinstance(info.get(k, ""), str) for k in ("author", "title", "kind", "builds_on")):
        return None, "submission.json: author, title, kind and builds_on must be text"
    author, title = info.get("author", "").strip(), " ".join(info.get("title", name).split())
    kind, builds_on = info.get("kind", "entry").strip() or "entry", info.get("builds_on", "").strip()
    if name == BASELINE:
        if author != MAINTAINER or kind != "baseline":
            return None, "the baseline belongs to cureboardhq"
    else:
        if not HANDLE.fullmatch(author) or not name.startswith(author.lower() + "-"):
            return None, "submission.json: author must be your GitHub handle, and the folder name must start with it (handle-short-name)"
        if kind != "entry":
            return None, 'submission.json: kind must be "entry"'
        pr_author = os.environ.get("PR_AUTHOR", "")
        if pr_author and pr_author != MAINTAINER and pr_author.lower() != author.lower():
            return None, f"submission.json: author is {author} but the pull request comes from {pr_author}"
    if not 1 <= len(title) <= 140 or any(unicodedata.category(c).startswith("C") for c in title):
        return None, "submission.json: title must be one line of plain text, 140 characters at most"
    if builds_on and not NAME.fullmatch(builds_on):
        return None, "submission.json: builds_on must be the folder name of another submission"
    return {"author": author, "title": title, "kind": kind, "builds_on": builds_on}, None


def check_requirements(path):
    """The lines of a submission's requirements.txt, or a reason to refuse it."""
    lines = []
    for raw in path.read_text().splitlines():
        line = " ".join(raw.split("#", 1)[0].split())
        if not line:
            continue
        if not (PINNED.fullmatch(line) or line in INDEXES):
            return None, f"requirements.txt: '{line[:80]}' is not allowed (only package==version, and the PyTorch CPU index)"
        lines.append(line)
    return lines, None


def pip_args(req_file):
    # Wheels only: installing never runs code from the package (no setup.py).
    return ["install", "--quiet", "--only-binary=:all:", "--disable-pip-version-check", "-r", str(req_file)]


class Sandbox:
    """One container image, one base environment built once, one copy of it per submission."""

    def __init__(self, workdir):
        self.dir = pathlib.Path(workdir)
        self.user = f"{os.getuid()}:{os.getgid()}"
        self.base = None

    def _docker(self, *args, timeout=None):
        return subprocess.run(["docker", "run", "--rm", "--user", self.user, "-e", "HOME=/tmp", *args],
                              capture_output=True, text=True, timeout=timeout)

    def _base(self):
        if self.base is None:
            base = self.dir / "base"
            base.mkdir()
            req = pathlib.Path("requirements.txt").resolve()
            r = self._docker("-v", f"{base}:/venv", "-v", f"{req}:/req/base.txt:ro", IMAGE, "sh", "-c",
                             "python -m venv /venv && /venv/bin/pip " + " ".join(pip_args("/req/base.txt")), timeout=30 * 60)
            if r.returncode != 0:
                raise SystemExit("sandbox: base environment failed: " + r.stderr[-2000:])
            self.base = base
        return self.base

    def environment(self, name, req_lines):
        """A fresh environment for one submission: the base packages plus its own requirements."""
        env = self.dir / f"env-{name}"
        shutil.copytree(self._base(), env, symlinks=True)
        if req_lines:
            req = self.dir / f"req-{name}.txt"
            req.write_text("\n".join(req_lines) + "\n")
            r = self._docker("-v", f"{env}:/venv", "-v", f"{req}:/req/sub.txt:ro", IMAGE,
                             "/venv/bin/pip", *pip_args("/req/sub.txt"), timeout=20 * 60)
            if r.returncode != 0:
                return None, "requirements.txt: " + (r.stderr.strip().splitlines() or ["pip failed"])[-1][:300]
        return env, None

    def run(self, env, sub, data, out, timeout):
        """Run predict() with no network and read-only inputs. Returns the CompletedProcess."""
        name = "cb-" + uuid.uuid4().hex[:12]
        mounts = ["-v", f"{env}:/venv:ro", "-v", f"{pathlib.Path('scripts/run.py').resolve()}:/cb/run.py:ro",
                  "-v", f"{sub.resolve()}:/sub:ro", "-v", f"{out.parent}:/out"]
        for f in INPUTS:
            if (data / f).exists():
                mounts += ["-v", f"{(data / f).resolve()}:/data/{f}:ro"]
        cmd = ["--name", name, "--network", "none", "--read-only", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--pids-limit", "1024", "--memory", "14g",
               "--shm-size", "2g", "--tmpfs", "/tmp:rw,exec,size=8g", "-e", "MPLCONFIGDIR=/tmp",
               *mounts, IMAGE, "/venv/bin/python", "/cb/run.py", "/sub", "/data", f"/out/{out.name}"]
        try:
            return self._docker(*cmd, timeout=timeout)
        finally:
            # On a timeout, the container and everything it started are stopped here.
            subprocess.run(["docker", "kill", name], capture_output=True)

    def drop(self, env):
        shutil.rmtree(env, ignore_errors=True)
