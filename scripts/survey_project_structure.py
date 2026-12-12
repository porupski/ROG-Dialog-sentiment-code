#!/usr/bin/env python3
"""Walk a directory tree and dump structure (dirs + files) to CSV, with
size (MB), mtime, ctime and — where the filesystem exposes it — birth
time. Used as the first-pass reconnaissance before designing the
master-results collector.

Usage
-----
    python misc/survey_project_structure.py [ROOT] [-o OUT.csv]
            [--exclude PATTERN ...] [--include-hidden]
            [--no-default-excludes]

Defaults
--------
ROOT       : current working directory
OUT        : misc/project_survey_<YYYYmmdd_HHMMSS>.csv under ROOT
EXCLUDES   : .git, __pycache__, .ipynb_checkpoints, .mypy_cache,
             .pytest_cache, node_modules, .venv, venv  (name-based)

Portable — safe to `scp` over to the remote and run with
`python survey_project_structure.py /cache/ivanp/projects/ROG-Dialog-sentiment-code/`.

Notes
-----
* `btime` (birth / creation) is populated only when the filesystem +
  Python version expose it (macOS/BSD always; Linux ext4 needs Python
  3.12+ and the statx() support). Column will be empty otherwise —
  fall back to `ctime` (inode change time) + `mtime` for ordering.
* Sizes are per-file; directory rows carry size_mb = "" by design (no
  recursive sum — avoids double-counting and keeps the row stable).
* Output is sorted by path for deterministic diffs across runs.
"""
import argparse
import csv
import datetime as dt
import fnmatch
import os
import sys

DEFAULT_EXCLUDES = [
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".pytest_cache",
    "node_modules",
    ".venv",
    "venv",
]


def iso(ts):
    if not ts:
        return ""
    try:
        return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%dT%H:%M:%S")
    except (OverflowError, OSError, ValueError):
        return ""


def birth_time(st):
    # macOS/BSD always; Linux ext4 only on Python 3.12+ with statx support.
    return getattr(st, "st_birthtime", None)


def matches_any(name, patterns):
    return any(fnmatch.fnmatch(name, p) for p in patterns)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument(
        "--exclude",
        action="append",
        default=[],
        help="additional name-glob to skip (repeatable). Matches dir OR file basename.",
    )
    ap.add_argument("--include-hidden", action="store_true", help="include dotfiles / dot-dirs")
    ap.add_argument("--no-default-excludes", action="store_true")
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")

    excludes = list(args.exclude)
    if not args.no_default_excludes:
        excludes += DEFAULT_EXCLUDES

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = args.output or os.path.join(root, "misc", f"project_survey_{stamp}.csv")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    rows = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # prune excluded / hidden dirs in-place so os.walk doesn't recurse
        dirnames[:] = [
            d for d in dirnames
            if not matches_any(d, excludes)
            and (args.include_hidden or not d.startswith("."))
        ]

        rel_dir = os.path.relpath(dirpath, root)
        depth = 0 if rel_dir == "." else rel_dir.count(os.sep) + 1

        try:
            st = os.lstat(dirpath)
            rows.append(
                {
                    "path":    rel_dir,
                    "name":    os.path.basename(dirpath) or os.path.basename(root),
                    "kind":    "dir",
                    "depth":   depth,
                    "size_mb": "",
                    "ext":     "",
                    "ctime":   iso(st.st_ctime),
                    "mtime":   iso(st.st_mtime),
                    "btime":   iso(birth_time(st)),
                }
            )
        except OSError:
            pass

        for fname in sorted(filenames):
            if not args.include_hidden and fname.startswith("."):
                continue
            if matches_any(fname, excludes):
                continue
            fpath = os.path.join(dirpath, fname)
            try:
                st = os.lstat(fpath)
            except OSError:
                continue
            rel_f = os.path.relpath(fpath, root)
            _, ext = os.path.splitext(fname)
            rows.append(
                {
                    "path":    rel_f,
                    "name":    fname,
                    "kind":    "file",
                    "depth":   depth + 1,
                    "size_mb": f"{st.st_size / (1024 ** 2):.4f}",
                    "ext":     ext.lstrip("."),
                    "ctime":   iso(st.st_ctime),
                    "mtime":   iso(st.st_mtime),
                    "btime":   iso(birth_time(st)),
                }
            )

    rows.sort(key=lambda r: r["path"])

    fieldnames = ["path", "name", "kind", "depth", "size_mb", "ext", "ctime", "mtime", "btime"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    n_dirs = sum(1 for r in rows if r["kind"] == "dir")
    n_files = sum(1 for r in rows if r["kind"] == "file")
    total_mb = sum(float(r["size_mb"]) for r in rows if r["size_mb"])
    print(f"wrote {out_path}", file=sys.stderr)
    print(f"  {n_dirs:>7d} dirs", file=sys.stderr)
    print(f"  {n_files:>7d} files", file=sys.stderr)
    print(f"  {total_mb:>10.1f} MB total (files only; dirs not summed)", file=sys.stderr)


if __name__ == "__main__":
    main()
