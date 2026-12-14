"""SHA-256 of the arrays a problem's prepare.py builds, to catch data that changed.

    python scripts/checksums.py <problem> <data dir> <output file>

Writes the checksums of every top-level .npy and .txt file of the data folder to the output file.
The first line names the version of prepare.py and split.csv they were built from. If
problems/<problem>/data.sha256 exists for that same version, the data must match it, or this exits
with an error: the source changed upstream, or the cached data was altered.
"""
import hashlib, pathlib, sys

problem, data, out = sys.argv[1], pathlib.Path(sys.argv[2]), pathlib.Path(sys.argv[3])
root = pathlib.Path("problems") / problem
version = hashlib.sha256(b"".join((root / f).read_bytes() for f in ("prepare.py", "split.csv") if (root / f).exists())).hexdigest()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


files = sorted(p for p in data.iterdir() if p.is_file() and p.suffix in (".npy", ".txt"))
if not any(p.name == "X_test.npy" for p in files):
    sys.exit(f"{data}: no X_test.npy")
text = f"# prepare {version}\n" + "".join(f"{digest(p)}  {p.name}\n" for p in files)
out.write_text(text)

recorded = root / "data.sha256"
if recorded.exists() and recorded.read_text().splitlines()[0] == f"# prepare {version}":
    if recorded.read_text() != text:
        old, new = set(recorded.read_text().splitlines()), set(text.splitlines())
        sys.exit(f"{problem}: the data does not match {recorded}.\n  expected: {sorted(old - new)}\n  got: {sorted(new - old)}")
    print(f"{problem}: data matches {recorded}")
else:
    print(f"{problem}: no checksums recorded for this prepare.py yet, they will be committed")
