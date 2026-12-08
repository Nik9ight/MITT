"""Clean re-selection under the no-test-leakage rule (RESEARCH_LOG step 14, pre-registered). Fully scripted.

R1 detector (with DIR01) -> R2 direction estimator (on R1's detector) -> R3 the winner's val-best config scored ONCE on test.
Candidate score = max val mean HOTA over the 486-config grid (HBGM + identity bank + OOB filter, ensemble=wavg).
Ties -> lower ID. Val grids of identical setups are reused (TRK09 = DET04-DIR01, TRK11 = DET06-DIR01).
Everything goes to experiments/track/TRK13_clean-reselection/ (status.log, summary.json); caches use the next free CACHE ids.
"""
import json, re, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid_hbgm import configs  # noqa: E402

PY = sys.executable
EXP = "TRK13_clean-reselection"
ROOT = paths.track_exp(EXP)
DETS = {"DET04": ("DET04_yolo11m-640_remap", 640), "DET05": ("DET05_yolo11m-832-neg_remap", 832),
        "DET06": ("DET06_yolo11m-640_remap-rfs0.2", 640), "DET07": ("DET07_yolo11l-640_remap", 640)}
DIRS = {"DIR01": "DIR01_fsl_pad050_letterbox", "DIR02": "DIR02_fsl_pad050_letterbox_wcbal",
        "DIR03": "DIR03_fsl_pad050_letterbox_wcbal_geom", "DIR04": "DIR04_fsl_pad100_letterbox_wcbal_geom"}
REUSE = {("DET04", "DIR01"): ("TRK09_hbgm-idbank-grid-protocols-A-D", "CACHE03_val-dets-dirfeat_DET04-DIR01"),
         ("DET06", "DIR01"): ("TRK11_hbgm-idbank-DET06-protocolA", "CACHE06_val-dets-dirfeat_DET06-DIR01")}
NAMES = [n for n, _ in configs()]


def say(m):
    line = f"[{time.strftime('%Y-%m-%d %H:%M')}] {m}"
    print(line, flush=True)
    with open(ROOT / "status.log", "a") as f:
        f.write(line + "\n")


def run(cmd, log, keep=None):
    say("run: " + " ".join(str(c) for c in cmd))
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=paths.WORK)
        for line in p.stdout:
            if keep is None or keep(line):
                f.write(line); f.flush()
        if p.wait():
            say(f"FAILED (exit {p.returncode}); see {log}")
            sys.exit(p.returncode)


def cache(kind, lineage):
    """Existing cache folder for this lineage, or the next free CACHEnn name."""
    for d in sorted(paths.CACHE.iterdir()):
        if d.name.endswith(f"_{kind}_{lineage}") and any(d.glob("*.npz")):
            return d.name, True
    n = max(int(re.match(r"CACHE(\d+)_", d.name).group(1)) for d in paths.CACHE.iterdir() if d.name.startswith("CACHE")) + 1
    return f"CACHE{n:02d}_{kind}_{lineage}", False


def val_score(det, dr):
    if (det, dr) in REUSE:
        grid, vc = REUSE[(det, dr)]
        say(f"{det}-{dr}: reusing val grid {grid}")
    else:
        vc, have = cache("val-dets-dirfeat", f"{det}-{dr}")
        if not have:
            run([PY, "scripts/cache_val.py", "--det", DETS[det][0], "--est", DIRS[dr], "--out", vc, "--imgsz", DETS[det][1]],
                paths.CACHE / vc / "cache.log")
        grid = f"{EXP}/val_{det}-{dr}"
        run([PY, "scripts/grid_hbgm.py", "--split", "val", "--exp", grid, "--bank", "--val-cache", vc],
            paths.TRACK / grid / "grid_val.log", keep=lambda l: l.startswith("[") or "capacity" in l)
    vals = {n: json.load(open(paths.TRACK / grid / "results" / "val" / f"{n}.json"))["mean_HOTA"] for n in NAMES}
    best = max(NAMES, key=lambda n: (vals[n], -NAMES.index(n)))
    say(f"{det}-{dr}: val mean HOTA {vals[best]:.2f} ({best})")
    return dict(score=vals[best], config=best, grid=grid, val_cache=vc)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    snaps = paths.SNAPSHOTS
    run([PY, "scripts/dataset_snapshot.py", snaps / "dataset_before_trk13.tsv"], ROOT / "snapshot_before.log")
    table = {}
    say("R1: detector selection (with DIR01)")
    for det in DETS:
        table[f"{det}-DIR01"] = val_score(det, "DIR01")
    det = max(DETS, key=lambda d: (table[f"{d}-DIR01"]["score"], -list(DETS).index(d)))
    say(f"R1 winner: {det}")
    say("R2: direction-estimator selection (on the R1 detector)")
    for dr in DIRS:
        if f"{det}-{dr}" not in table:
            table[f"{det}-{dr}"] = val_score(det, dr)
    dr = max(DIRS, key=lambda x: (table[f"{det}-{x}"]["score"], -list(DIRS).index(x)))
    win = table[f"{det}-{dr}"]
    say(f"R2 winner: {dr}  ->  final combination {det}-{dr} (val mean HOTA {win['score']:.2f})")

    say("R3: test caches for the winner (built only if new)")
    td, have = cache("test-dets", det)
    if not have:
        run([PY, "scripts/cache_dets.py", paths.DET / DETS[det][0] / "weights" / "best.pt", DETS[det][1], "--out", td],
            ROOT / f"{td}.log", keep=lambda l: "deprecated" not in l)
    tf, have = cache("test-dirfeat", f"{det}-{dr}")
    if not have:
        run([PY, "scripts/cache_dirfeat.py", "--dets", td, "--est", DIRS[dr], "--out", tf], ROOT / f"{tf}.log")
    vc = win["val_cache"]
    say("R3: scoring the val-selected config ONCE on test")
    run([PY, "scripts/protocol_a.py", "--exp", f"{EXP}/final_test", "--val-from", win["grid"], "--bank",
         "--test-dets", td, "--test-dirfeat", tf, "--val-cache", vc], ROOT / "final_test.log",
        keep=lambda l: l.startswith("A =") or l.startswith("test HOTA"))
    final = json.load(open(paths.TRACK / EXP / "final_test" / "results" / "protocol_A.json"))
    json.dump(dict(rule="RESEARCH_LOG step 14", table=table, detector=det, estimator=dr, test_caches=[td, tf],
                   final=final), open(ROOT / "summary.json", "w"), indent=1)
    run([PY, "scripts/dataset_snapshot.py", snaps / "dataset_after_trk13.tsv"], ROOT / "snapshot_after.log")
    run([PY, "scripts/dataset_snapshot.py", snaps / "dataset_before_trk13.tsv", snaps / "dataset_after_trk13.tsv"],
        ROOT / "snapshot_compare.log")
    say("done: " + open(ROOT / "snapshot_compare.log").read().strip().splitlines()[-1])


if __name__ == "__main__":
    main()
