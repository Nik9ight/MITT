"""Offline tracklet stitching (RESEARCH_LOG step 16): a post-processing pass over HBGM's matched rows, before interpolation.

Tracklet = maximal set of rows with the same (visibility, intracorp, intraop) ID triple. Linking primitive link(a, b, L):
tracklet b's group joins tracklet a's group at level L and at every coarser level. At each level b's whole group moves if no
two tracklets of the union share a frame, else only the part already moved at the finer level; if that collides too, the
link is refused. So IDs never collide and visibility ⊂ intracorp ⊂ intraop stays consistent.

  S1 gap closing (st_gap, visibility level): a visibility track that ends and another that starts 0 < gap ≤ st_gap s later,
     end boxes ≤ st_ctr of the frame diagonal apart (centre distance) and, if st_cls, the same consensus class. Greedy by
     distance, one successor / predecessor per track end. (Training labels never split a visibility track over a gap < 4 s.)
  S3 intraop capacity merge (st_iop): per consensus class, while it has more intraop IDs than its training capacity, merge
     the time-disjoint pair with the closest mean direction feature (the paper's §4.5 max-instance constraint, globally).
  S2 intracorp re-join (st_icorp): inside one intraop ID, consecutive intracorp segments with a gap ≤ st_icorp s are re-joined
     unless an exchange is evidenced: a tracklet of another consensus class lasting ≥ st_ev s inside the gap, whose mean
     direction is within same_dir of the earlier segment's last-second direction (Eq. 11, with st_ev s of evidence).
  S4 operator relabel (st_op, step 17): grasper identity is operator identity (training labels: one intraop ID per
     MSLH / ASRH / MSRH in every video). Grasper units (visibility tracks or intracorp segments, st_op_unit) whose
     confidence-weighted operator distribution has top-1 − top-2 margin ≥ st_op take their operator's intraop label. Labels
     are mapped to operators by Hungarian matching on the confident units' boxes; the strongest units go first; a move that
     would put two tracks on one ID in a frame is skipped. A visibility track that leaves part of its intracorp segment
     behind gets a new intracorp ID.
  S5 learned long-gap re-join (st_link, step 28 / plan A5b): inside one intraop ID, consecutive intracorp segments whose gap
     exceeds S2's window (st_icorp, else 30 s) are re-joined when the appearance-free linker (linker.py, trained on train GT
     junctions) gives probability >= st_link, unless both segments' operator evidence is confident (margin >= 0.2) and points
     to different hands. Gaps and velocities use real time (seconds from the video frame numbers), as in its training pairs.
Order S1 → S3 → S2 → S5 → S4. Consensus class = confidence-weighted vote over the rows' detection classes. Times are in seconds.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

from hbgm import DIAG

STITCH_DEFAULTS = dict(
    st_gap=None,    # S1: max visibility gap to close, seconds; None = off
    st_cls=True,    # S1: require the same consensus class on both sides
    st_ctr=0.15,    # S1: max centre distance between the two track ends, fraction of the frame diagonal
    st_iop=False,   # S3: merge intraop IDs per class down to the identity-bank capacity
    st_icorp=None,  # S2: max intracorp gap to re-join inside one intraop ID, seconds; None = off
    st_ev=1.0,      # S2: an exchange needs a tracklet of another class lasting at least this many seconds inside the gap
    st_op=None,     # S4: min operator margin (top-1 − top-2) for a grasper unit to take its operator's intraop ID; None = off
    st_op_unit="vis",  # S4: unit = "vis" (visibility track) or "icorp" (intracorp segment)
    st_link=None,   # S5: min linker probability to re-join a gap longer than S2's window; None = off (TRK15-24)
    st_link_model=None,  # S5: linker JSON; None = TRK25's linker.json
)
LINK_MODEL = "TRK25_planA5b_linker_valsel/linker.json"
LEVELS = ("vis", "icorp", "iop")
N_CLS = 7
GRASPER = 0


def enabled(p):
    return (p["st_gap"] is not None or p["st_iop"] or p["st_icorp"] is not None or p["st_op"] is not None
            or p["st_link"] is not None)


def _unit(v):
    return v / max(np.linalg.norm(v), 1e-9)


def _centre(b):
    return np.stack([(b[..., 0] + b[..., 2]) / 2, (b[..., 1] + b[..., 3]) / 2], -1)


class Stitcher:
    def __init__(self, h, cls, feat, fps, op=None):
        self.h, self.fps = h, fps
        trip, tid = np.unique(h[:, 1:4], axis=0, return_inverse=True)
        self.tid = tid.ravel()
        n = len(trip)
        self.lab = {lv: trip[:, k].copy() for k, lv in enumerate(LEVELS)}
        self.mem = {lv: {} for lv in LEVELS}
        for lv in LEVELS:
            for x in range(n):
                self.mem[lv].setdefault(self.lab[lv][x], set()).add(x)
        order = np.argsort(h[:, 0], kind="stable")
        rows = [[] for _ in range(n)]
        for r in order:
            rows[self.tid[r]].append(r)
        self.frames = [h[r, 0].astype(np.int64) for r in rows]  # sorted
        self.rows_of = rows
        self.t0 = np.array([f[0] for f in self.frames]); self.t1 = np.array([f[-1] for f in self.frames])
        self.votes = np.zeros((n, N_CLS)); np.add.at(self.votes, (self.tid, cls.astype(int)), h[:, 8])
        self.fsum = np.zeros((n, feat.shape[1])); np.add.at(self.fsum, self.tid, feat)
        self.fmean = np.array([_unit(v) for v in self.fsum])
        if op is not None:  # confidence-weighted operator evidence over MSLH / ASRH / MSRH (columns 1-3 of op_prob)
            self.opsum = np.zeros((n, 3)); np.add.at(self.opsum, self.tid, h[:, 8:9] * op[:, 1:4])
        self.nrows = np.bincount(self.tid, minlength=n)
        self.next = max(int(self.lab[lv].max()) for lv in LEVELS) + 1  # fresh labels
        self.box0 = np.array([h[r[0], 4:8] for r in rows]); self.box1 = np.array([h[r[-1], 4:8] for r in rows])
        self.fend = np.array([_unit(feat[[i for i in r if h[i, 0] > h[r[-1], 0] - fps]].sum(0)) for r in rows])  # last second

    def gcls(self, lv, g):
        return int(np.argmax(self.votes[list(self.mem[lv][g])].sum(0)))

    def clash(self, X, Y):
        """Do the tracklets of Y that are not in X share a frame with X?"""
        Y = Y - X
        if not X or not Y:
            return False
        fx = np.concatenate([self.frames[x] for x in X]); fy = np.concatenate([self.frames[y] for y in Y])
        if fx.max() < fy.min() or fy.max() < fx.min():
            return False
        return np.intersect1d(fx, fy).size > 0

    def link(self, a, b, lv):
        plan, moved = [], None
        for L in LEVELS[LEVELS.index(lv):]:
            A = self.mem[L][self.lab[L][a]]
            full = self.mem[L][self.lab[L][b]] | (moved or set())
            move = full if not self.clash(A, full) else moved
            if move is None or self.clash(A, move):
                return False
            plan.append((L, set(move) - A)); moved = set(move)
        for L, move in plan:
            la = self.lab[L][a]
            for x in move:
                g = self.mem[L][self.lab[L][x]]; g.discard(x)
                if not g:
                    del self.mem[L][self.lab[L][x]]
                self.lab[L][x] = la; self.mem[L][la].add(x)
        return True

    def s1(self, gap, ctr, same_cls):
        G = list(self.mem["vis"])
        end = np.array([max(self.mem["vis"][g], key=lambda x: self.t1[x]) for g in G])
        start = np.array([min(self.mem["vis"][g], key=lambda x: self.t0[x]) for g in G])
        d = self.t0[start][None, :] - self.t1[end][:, None]
        dist = np.linalg.norm(_centre(self.box1[end])[:, None] - _centre(self.box0[start])[None], axis=2) / DIAG
        ok = (d > 0) & (d <= gap * self.fps) & (dist <= ctr)
        if same_cls:
            gc = np.array([self.gcls("vis", g) for g in G])
            ok &= gc[:, None] == gc[None, :]
        used_a, used_b = set(), set()
        for i, j in sorted(zip(*np.nonzero(ok)), key=lambda ij: (dist[ij], d[ij])):
            if i in used_a or j in used_b:
                continue
            if self.link(end[i], start[j], "vis"):
                used_a.add(i); used_b.add(j)

    def s3(self, cap):
        while True:
            by_cls = {}
            for g in self.mem["iop"]:
                by_cls.setdefault(self.gcls("iop", g), []).append(g)
            best = None
            for c, gs in by_cls.items():
                if len(gs) <= cap[c]:
                    continue
                F = {g: _unit(self.fsum[list(self.mem["iop"][g])].sum(0)) for g in gs}
                for i, gi in enumerate(gs):
                    for gj in gs[i + 1:]:
                        dd = 1 - float(F[gi] @ F[gj])
                        if (best is None or dd < best[0]) and not self.clash(self.mem["iop"][gi], self.mem["iop"][gj]):
                            best = (dd, gi, gj)
            if best is None:
                return
            _, gi, gj = best
            big, small = sorted((gi, gj), key=lambda g: -len(self.mem["iop"][g]))
            if not self.link(next(iter(self.mem["iop"][big])), next(iter(self.mem["iop"][small])), "iop"):
                return

    def s2(self, gap, ev, same_dir):
        span = lambda k: (min(self.t0[x] for x in self.mem["icorp"][k]), max(self.t1[x] for x in self.mem["icorp"][k]))
        tcls = np.argmax(self.votes, 1)
        for g in list(self.mem["iop"]):
            if g not in self.mem["iop"]:
                continue
            segs = sorted({self.lab["icorp"][x] for x in self.mem["iop"][g]}, key=lambda k: span(k)[0])
            cur = segs[0] if segs else None
            for nxt in segs[1:]:
                (_, e), (s, _) = span(cur), span(nxt)
                if not 0 < s - e <= gap * self.fps:
                    cur = nxt; continue
                last = max(self.mem["icorp"][cur], key=lambda x: self.t1[x])
                first = min(self.mem["icorp"][nxt], key=lambda x: self.t0[x])
                inside = np.minimum(self.t1, s - 1) - np.maximum(self.t0, e + 1) + 1
                exch = (inside >= ev * self.fps) & (tcls != self.gcls("icorp", cur)) & \
                       (1 - self.fmean @ self.fend[last] < same_dir)
                if not exch.any() and self.link(last, first, "icorp"):
                    continue  # cur is now cur ∪ nxt
                cur = nxt

    def s5(self, thr, model, min_gap, sec, margin=0.2):
        from linker import junction_features, predict
        seg_rows = lambda k: sorted((r for x in self.mem["icorp"][k] for r in self.rows_of[x]), key=lambda r: self.h[r, 0])
        def opq(k):
            q = self.opsum[list(self.mem["icorp"][k])].sum(0); q = q / max(q.sum(), 1e-9); srt = np.sort(q)
            return int(np.argmax(q)), float(srt[-1] - srt[-2])
        for g in list(self.mem["iop"]):
            if g not in self.mem["iop"]:
                continue
            span = lambda k: (min(self.t0[x] for x in self.mem["icorp"][k]), max(self.t1[x] for x in self.mem["icorp"][k]))
            segs = sorted({self.lab["icorp"][x] for x in self.mem["iop"][g]}, key=lambda k: span(k)[0])
            cur = segs[0] if segs else None
            for nxt in segs[1:]:
                ra, rb = seg_rows(cur), seg_rows(nxt)
                ta, tb = sec[self.h[ra, 0].astype(int)], sec[self.h[rb, 0].astype(int)]
                if not (span(nxt)[0] > span(cur)[1] and tb[0] - ta[-1] > min_gap):
                    cur = nxt; continue
                (oa, ma), (ob, mb) = opq(cur), opq(nxt)
                if ma >= margin and mb >= margin and oa != ob:
                    cur = nxt; continue
                f = junction_features(ta, self.h[ra, 4:8], tb, self.h[rb, 4:8], self.gcls("icorp", cur))
                last = max(self.mem["icorp"][cur], key=lambda x: self.t1[x])
                first = min(self.mem["icorp"][nxt], key=lambda x: self.t0[x])
                if predict(model, f)[0] >= thr and self.link(last, first, "icorp"):
                    continue  # cur is now cur ∪ nxt
                cur = nxt

    def s4(self, margin, unit):
        lv = "vis" if unit == "vis" else "icorp"
        units = [g for g in self.mem[lv] if self.gcls(lv, g) == GRASPER]
        ev = {}
        for g in units:
            m = list(self.mem[lv][g]); q = self.opsum[m].sum(0); q = q / max(q.sum(), 1e-9); srt = np.sort(q)
            iop = np.bincount(np.repeat(self.lab["iop"][m].astype(np.int64), self.nrows[m])).argmax()
            ev[g] = (int(np.argmax(q)), float(srt[-1] - srt[-2]), int(self.nrows[m].sum()), iop)
        conf = [g for g in units if ev[g][1] >= margin]
        if not conf:
            return
        labels = sorted({ev[g][3] for g in conf})
        W = np.zeros((len(labels), 3))
        for g in conf:
            W[labels.index(ev[g][3]), ev[g][0]] += ev[g][2]
        op_label = {}
        for i, k in zip(*linear_sum_assignment(-W)):
            if W[i, k] > 0:
                op_label[k] = labels[i]
        for k in range(3):
            if k not in op_label:
                op_label[k] = self.next; self.next += 1
        for g in sorted(conf, key=lambda g: -ev[g][2] * ev[g][1]):
            if g not in self.mem[lv]:
                continue
            X, target = set(self.mem[lv][g]), op_label[ev[g][0]]
            if all(self.lab["iop"][x] == target for x in X) or self.clash(self.mem["iop"].get(target, set()), X):
                continue
            if lv == "vis":  # keep the hierarchy: a visibility track leaving part of its intracorp segment gets a new one
                for k in {self.lab["icorp"][x] for x in X}:
                    part = self.mem["icorp"][k] & X
                    if part != self.mem["icorp"][k]:
                        self._relabel("icorp", part, self.next); self.next += 1
            self._relabel("iop", X, target)

    def _relabel(self, L, X, new):
        for x in X:
            g = self.mem[L][self.lab[L][x]]; g.discard(x)
            if not g:
                del self.mem[L][self.lab[L][x]]
            self.lab[L][x] = new; self.mem[L].setdefault(new, set()).add(x)

    def rows(self):
        h = self.h.copy()
        for k, lv in enumerate(LEVELS):
            h[:, 1 + k] = self.lab[lv][self.tid]
        return h


def stitch(h, cls, feat, fps, p, same_dir, cap, op=None, sec=None):
    """h: HBGM history rows (t, vis, icorp, iop, x1, y1, x2, y2, conf); cls / feat / op: the rows' detection classes, unit
    direction features and operator probabilities (needed for st_op / st_link); sec: real time in seconds of every sequence
    frame (needed for st_link). Returns h with stitched IDs."""
    if not len(h):
        return h
    s = Stitcher(h, cls, feat, fps, op)
    if p["st_gap"] is not None:
        s.s1(p["st_gap"], p["st_ctr"], p["st_cls"])
    if p["st_iop"]:
        assert cap is not None, "st_iop needs the identity bank's capacities (iop_bank)"
        s.s3(cap)
    if p["st_icorp"] is not None:
        s.s2(p["st_icorp"], p["st_ev"], same_dir)
    if p["st_link"] is not None:
        import json
        import paths
        assert op is not None and sec is not None, "st_link needs operator probabilities and real frame times"
        model = json.load(open(p["st_link_model"] or (paths.TRACK / LINK_MODEL)))
        s.s5(p["st_link"], model, p["st_icorp"] if p["st_icorp"] is not None else model["min_gap"], np.asarray(sec))
    if p["st_op"] is not None:
        assert op is not None, "st_op needs the rows' operator probabilities"
        s.s4(p["st_op"], p["st_op_unit"])
    return s.rows()
