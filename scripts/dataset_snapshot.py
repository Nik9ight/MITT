"""Record (relative path, size, mtime_ns) of every file under the dataset, read-only.
Usage: python dataset_snapshot.py <out.tsv>        -> write a snapshot
       python dataset_snapshot.py <a.tsv> <b.tsv>  -> compare two snapshots
"""
import os, sys

import paths

ROOT = str(paths.DATA)


def snap(out):
    if not paths.DATA.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {paths.DATA}")
    n = 0
    with open(out, "w") as f:
        for dp, dns, fns in os.walk(ROOT):
            dns.sort()
            for fn in sorted(fns):
                p = os.path.join(dp, fn); st = os.stat(p)
                f.write(f"{os.path.relpath(p, ROOT)}\t{st.st_size}\t{st.st_mtime_ns}\n"); n += 1
    print(f"{n} files -> {out}")


def compare(a, b):
    A = dict(l.rstrip("\n").split("\t", 1) for l in open(a)); B = dict(l.rstrip("\n").split("\t", 1) for l in open(b))
    added, removed = sorted(B.keys() - A.keys()), sorted(A.keys() - B.keys())
    changed = sorted(k for k in A.keys() & B.keys() if A[k] != B[k])
    print(f"{len(A)} vs {len(B)} files | added {len(added)} | removed {len(removed)} | size/mtime changed {len(changed)}")
    for k in (added + removed + changed)[:20]:
        print("  ", k)
    print("DATASET UNCHANGED" if not (added or removed or changed) else "DATASET CHANGED")


if __name__ == "__main__":
    snap(sys.argv[1]) if len(sys.argv) == 2 else compare(sys.argv[1], sys.argv[2])
