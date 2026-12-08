"""SurgiTrack's Harmonizing Bipartite Graph Matching (HBGM) tracker, implemented from the paper (§4.4, Fig. 3c).

One pass over a video produces identities for all three perspectives at once: every track carries a visibility,
an intracorporeal and an intraoperative ID.

Per frame:
  1. First association: confirmed Active + Lost tracks vs high-score detections. Cost (Eq. 7–10):
        (1 - w_dir) * (1 - IoU) + w_dir * cosdist(θ_track, θ_det) / 2 + w_conf * (1 - conf),
        class mismatch = forbidden (Eq. 10's τ, set above any threshold). Hungarian, accept cost < match_thresh.
  2. Second association (BYTE, optional): remaining Active tracks vs low-score detections, IoU only (cost < 0.5).
  3. Tentative tracks vs remaining high detections (same cost, < 0.7); unmatched tentative tracks are removed.
  4. Unmatched Active tracks become Lost.
  5. Class-direction consistency (Eq. 11): an unmatched new-tool detection whose direction matches an inactive track
     (cosdist < same_dir) but whose class differs ⇒ that track's tool left the body: state OOB.
  6. Recovery (§4.4.3): remaining detections (conf ≥ new_thresh) vs inactive (OOCV/OOB) tracks of the same class with
     cosdist < rec_thresh; Hungarian on cosdist. Re-activation from OOCV ⇒ new visibility ID; from OOB ⇒ new
     visibility + intracorporeal IDs; the intraoperative ID is kept (hierarchical IDs, §4.4.2 B).
  7. Remaining detections with conf ≥ new_thresh start tentative tracks with new IDs in all three perspectives.
  Lost tracks expire BEFORE association when their age exceeds lost_sec; newly Lost tracks are checked again after
  matching. Expiry ends the visibility trajectory; re-matches at or within lost_sec keep all three IDs.
Post-processing (Fig. 3c): linear interpolation of a visibility track's box over gaps ≤ interp_sec.

Intraoperative identity bank (iop_bank, TRK08; off by default so TRK06/07 reproduce):
  intraop IDs are slots per class with a capacity learned from the training labels (kb.intraop_capacity: grasper 3, others
  1 = the maximum number of simultaneous instances; RESEARCH_LOG §6 step 6, the paper's §4.5 max-instance constraint).
  A new (or recovered-into-conflict) track takes: the nearest free slot of its class (if its direction prototype is within
  rec_thresh, or the class is at capacity); else a new slot while under capacity; else the slot of a merely Lost holder of
  that class (the same tool re-detected; the holder is moved to OOCV); else an overflow slot. Two live tracks never
  share an intraop ID. Slot prototypes follow their holder's direction features (EMA).
  Overflow is temporary: every frame, an Active track on an overflow slot migrates to one of its class's capacity slots
  as soon as one is free or held only by a Lost track (grasper: only if that slot's direction prototype is within
  rec_thresh). Without this, an overflow ID sticks to the track for life (ANA02: half of all hook boxes ended up on overflow IDs).
  Whenever a track takes the slot of a merely Lost holder (at creation or migration), it is the same tool re-detected
  within lost_sec: it inherits the holder's visibility and intracorporeal IDs too (paper: Lost tracks are re-activated
  for all perspectives), and the holder is removed.
  Any other reassignment of an existing intraop ID starts fresh visibility and intracorporeal IDs. Emitted history is
  immutable: a lower-level ID must never acquire a second parent. Initial slot allocation keeps the fresh child IDs.

Assignment policy: finite edges strictly below the gate are eligible. Maximize the number of eligible matches, then
minimize their total cost; rejected edges never participate in the optimization (including vote/recovery passes).

Bank-guided birth (birth_conf, ANA03; off by default): after steps 1–7, a still-unused detection with
birth_conf <= conf < new_thresh may bring back a tool only if its class has a FREE slot (no live holder) whose direction
prototype is within rec_thresh. The inactive track that last held that slot is re-activated, with the same ID rules as
recovery; if there is none, a track starts on that slot. Duplicates of a visible tool cannot pass (its slot is held).
A tool never seen confidently cannot be born this way (no slot yet).

Cost ensemble (ensemble, step 13; paper Table 5: Avg 37.4 / Vote 56.4 / w.A.V 61.5 HOTA; the paper does not define the
vote, so this is our design, disclosed in RESEARCH_LOG). Three voters each solve their own one-to-one assignment inside
their own gate: overlap (1 - IoU, any overlap), direction (cos-dist < rec_thresh) and centre distance (< ctr_gate of the
frame diagonal); class mismatch is forbidden for all. Vote weights reuse w_dir: direction w_dir, overlap and centre
(1 - w_dir)/2 each. "vote" = weighted majority (vote share >= 0.5), with the weighted-average cost only as tie-break.
"wav" = (1 - lam) * weighted-average cost + lam * (1 - vote share), accepted below the usual threshold. Applied to the
first association and the tentative-track association; the BYTE pass and recovery are unchanged.

Class consensus (cls_pen, step 16; off by default). A detector class flip no longer breaks a track: in the first association,
the BYTE pass and the tentative association a class mismatch costs +cls_pen instead of being forbidden. A track's class is the
confidence-weighted vote over the classes of its matched detections; when the vote's winner changes (applied after all of the
frame's matches) and the bank is on, the track takes a slot of its new class. Recovery and Eq. 11 stay class-strict.

All time parameters are in seconds and converted with the sequence fps, so one config runs at 1 fps (val) or 25 fps (test).

Frame-rate invariance (step 20; both off by default, and both are exact no-ops at 1 fps, where every threshold was tuned):
  kf_sec  - identity decisions only on keyframes t ≡ 0 (mod K), K = round(kf_sec * fps), phase fixed by the first frame.
            Every frame: first + BYTE association, tentative tracks matched to leftover high detections (box/feature only),
            Active -> Lost, Lost -> OOCV, EMA updates, outputs. Keyframes only: tentative confirmation / removal, class-consensus
            switch, Eq. 11 OOB, recovery, births + bank slot choice, bank-guided birth, overflow migration. Between keyframes,
            unmatched high-score detections stay unused. So each decision happens once per kf_sec, as on 1 fps val.
  ema_sec - `ema` is a per-second factor: per matched frame the EMA uses ema ** (1 / fps) (same memory in seconds at any rate).
Tentative tracks never update a bank slot prototype (at 1 fps no tentative track reaches that point, so this is a no-op there).
Recovery / exchange scope (step 23; both off by default): rec_lost puts Lost tracks into the direction-only recovery pool
(a recovered Lost track keeps all three IDs); eq11_all runs Eq. 11 over every detection with conf >= new_thresh,
matched or not, instead of only the unmatched ones.

EXPERIMENT_PLAN v2 Phase A switches (step 27; all off by default, so S0 = TRK22 reproduces exactly):
  cmc       - A1 camera-motion compensation: step() receives the frame's 2x3 warp (previous frame -> this frame, pixel
              coordinates; run_hbgm loads it from a CMC cache) and moves the stored box of every Active / Lost / Tentative
              track before association (centre by the warp, width / height by its scale). Lost boxes accumulate warps.
  op_veto   - A2 operator veto on the BYTE pass: a low-score pair is forbidden when the detection's top operator is a hand
              (not null) with probability > op_veto and differs from the track's hand operator (argmax of the summed op_prob
              of its matched detections; a track whose argmax is null is exempt).
  gate_sigma, gate_alpha - A3 confidence-gated embedding update (Deep OC-SORT): per matched detection with score s,
              a = gate_alpha + (1 - gate_alpha) * (1 - (s - sigma) / (1 - sigma)) if s > sigma, else no update; no update
              either when the box overlaps another detection of the frame (conf >= t_low) with IoU > 0.5. a is per second
              when ema_sec (a ** (1/fps) per frame). The gate applies to the track feature and its bank-slot prototype.
  gsi_gap   - A5a GSI (StrongSORT): replaces the linear interpolation by a linear fill of a visibility track's gaps
              <= gsi_gap seconds followed by Gaussian-process smoothing of its boxes (fixed RBF, StrongSORT tau = 10,
              length scale clip(tau * log(tau^3 / n), 1/tau, tau^2) computed on the track's 25 fps-equivalent length n and
              converted back to the sequence rate). Offline.
  gal_k, gal_sim - C2 memory gallery (step 29): each track keeps the features of its gal_k highest-confidence matched
              detections (conf >= t_high, no IoU > 0.5 overlap with another detection of the frame). Recovery (step 6) uses
              1 - max (gal_sim "max") or 1 - mean of the top-3 (gal_sim "top3") gallery similarities instead of the EMA
              feature, and forbids pairs whose operators clash (track's summed-operator argmax is a hand, detection's top
              hand operator has p > 0.7 and differs). Online.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULTS = dict(
    w_dir=0.5,         # weight of direction vs IoU in the association cost (paper: α, β unspecified)
    w_conf=0.0,        # weight of (1 - conf), the paper's class term 1 - S for same-class pairs
    match_thresh=0.8,  # accept first-association pairs with cost below this (BoT-SORT default)
    t_high=0.5, t_low=0.1, new_thresh=0.6,   # BoT-SORT eval defaults
    second_assoc=True,
    rec_thresh=0.25,   # recovery: cosine distance below this (BoT-SORT appearance_thresh)
    same_dir=0.25,     # Eq. 11: "same direction" if cosine distance below this
    ema=0.9,           # track direction feature smoothing (BoT-SORT default)
    lost_sec=5.0,      # paper: Lost state lasts 5 s
    interp_sec=0.8,    # post-processing gap fill (20 frames at 25 fps, the common GSI/linear-interp default)
    iop_bank=None,     # intraoperative identity bank: per-class slot capacity (list of 7 ints) or None = off (TRK06/07)
    birth_conf=None,   # bank-guided birth (needs iop_bank): min conf of a leftover detection that may revive a free slot; None = off
    ensemble="wavg",   # how association cues combine (paper Table 5): "wavg" (weighted average, TRK06-10), "vote", "wav"
    lam=0.5,           # "wav" only: weight of the vote term vs the weighted-average cost
    ctr_gate=0.15,     # "vote"/"wav": centre-distance voter gate, as a fraction of the frame diagonal
    cls_pen=None,      # class consensus: cost added to a class-mismatched pair; None = mismatch forbidden (TRK06-14)
    kf_sec=None,       # step 20: identity decisions every kf_sec seconds (keyframes); None = every frame (TRK06-18)
    ema_sec=False,     # step 20: ema is per second (ema ** (1/fps) per frame); False = per update (TRK06-18)
    rec_lost=False,    # step 23: Lost tracks also enter direction-only recovery (keep all IDs); False = OOCV/OOB only
    eq11_all=False,    # step 23: Eq. 11 checks every detection with conf >= new_thresh (matched or not); False = unmatched only
    cmc=None,          # step 27 A1: CMC variant name (warps loaded by run_hbgm, e.g. "sparse_t0.3", "ecc"); None = off
    op_veto=None,      # step 27 A2: operator-veto probability on the BYTE pass (e.g. 0.7); None = off
    gate_sigma=None,   # step 27 A3: confidence gate sigma (e.g. 0.4); None = fixed EMA (TRK06-23)
    gate_alpha=None,   # step 27 A3: alpha_f of the gate (per second with ema_sec); None = ema
    gsi_gap=None,      # step 27 A5a: GSI max gap in seconds (replaces interp_sec); None = linear interpolation
    gal_k=None,        # step 29 C2: memory-gallery size for recovery; None = EMA feature (TRK06-25)
    gal_sim="max",     # step 29 C2: gallery similarity, "max" or "top3"
)
GAL_OP_P = 0.7  # C2 recovery operator gate (A2's veto probability)
LOST, ACTIVE, TENTATIVE, OOCV, OOB = "lost", "active", "tentative", "oocv", "oob"
DIAG = float(np.hypot(854, 480))  # frame diagonal in the detections' pixel space


def warp_boxes(b, W):
    """Move xyxy boxes by a 2x3 similarity / Euclidean warp: centre by W, width and height by W's scale."""
    c = np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
    c = c @ W[:, :2].T + W[:, 2]
    sc = float(np.sqrt(abs(np.linalg.det(W[:, :2]))))
    wh = np.stack([b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1) * sc / 2
    return np.concatenate([c - wh, c + wh], 1)


GSI_TAU = 10  # StrongSORT GSInterpolation default (frames at 25 fps here)


def gsi_smooth(t, y, fps):
    """StrongSORT GaussianSmooth on one track: GP regression (fixed RBF, sklearn defaults: alpha 1e-10, zero mean) of y (n x k)
    on frames t, length scale from the track's 25 fps-equivalent length, converted back to the sequence rate."""
    n25 = len(t) * 25.0 / fps
    ls = float(np.clip(GSI_TAU * np.log(GSI_TAU ** 3 / n25), GSI_TAU ** -1, GSI_TAU ** 2)) * fps / 25.0
    d = (t[:, None] - t[None, :]) / ls
    K = np.exp(-0.5 * d * d)
    from scipy.linalg import cho_factor, cho_solve
    try:
        L = cho_factor(K + 1e-10 * np.eye(len(t)), lower=True)
    except np.linalg.LinAlgError:
        return y  # not positive definite (sklearn would raise): leave this track unsmoothed
    return K @ cho_solve(L, y)


def iou_matrix(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2]); br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(br - tl, 0, None), axis=2)
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None, :] - inter, 1e-9)


class Track:
    __slots__ = ("vis", "icorp", "iop", "state", "box", "feat", "cls", "last", "hits", "votes", "opsum", "gal")

    def __init__(self, ids, box, feat, cls, t, state, conf=1.0):
        self.vis, self.icorp, self.iop = ids
        self.box, self.feat, self.cls, self.last, self.hits, self.state = box, feat, cls, t, 1, state
        self.votes = {int(cls): float(conf)}  # confidence-weighted class votes of its detections (cls_pen)
        self.opsum = None  # summed operator probabilities of its detections (op_veto)
        self.gal = []      # C2: (conf, feature) of its best-quality detections

    def add_op(self, op):
        if op is not None:
            self.opsum = op.astype(np.float64).copy() if self.opsum is None else self.opsum + op

    def update(self, box, feat, t, ema, cls, conf, op=None):
        """ema None = gated out (A3): box, time and votes are updated, the feature is not."""
        self.box, self.last, self.hits = box, t, self.hits + 1
        if ema is not None:
            f = ema * self.feat + (1 - ema) * feat
            self.feat = f / max(np.linalg.norm(f), 1e-9)
        self.votes[int(cls)] = self.votes.get(int(cls), 0.0) + float(conf)
        self.add_op(op)


class HBGM:
    def __init__(self, fps, **params):
        self.p = {**DEFAULTS, **params}
        self.fps = fps
        self._al = None
        self.lost_frames = self.p["lost_sec"] * fps
        self.K = 1 if self.p["kf_sec"] is None else max(1, int(round(self.p["kf_sec"] * fps)))
        self.ema = self.p["ema"] ** (1.0 / fps) if self.p["ema_sec"] else self.p["ema"]
        self.tracks, self.next = [], {"vis": 0, "icorp": 0, "iop": 0}
        self.slots = {}    # iop_bank: class -> {iop id: direction prototype}
        self.history = []  # (t, vis, icorp, iop, x1, y1, x2, y2, conf) for every matched detection
        self.hist_j = []   # per history row: index of the detection within that frame's input (bookkeeping only)

    def _new(self, kind):
        self.next[kind] += 1
        return self.next[kind]

    @staticmethod
    def _merge(tr, holder):
        """tr continues a Lost track of the same tool: it inherits the holder's visibility and intracorporeal IDs
        (paper: a Lost track is re-activated for all perspectives) and the holder is removed."""
        tr.vis, tr.icorp, tr.iop = holder.vis, holder.icorp, holder.iop
        holder.state = "removed"
        if tr.state == TENTATIVE:
            tr.state = ACTIVE

    def _set_slot(self, tr, sid):
        """Assign a bank parent without giving an emitted child ID a second parent.

        A Lost-holder merge already transfers the holder's complete ID tuple. Other
        parent changes start new child trajectories; initial allocation uses iop=-1.
        """
        if tr.iop != sid and tr.iop != -1:
            tr.vis, tr.icorp = self._new("vis"), self._new("icorp")
        tr.iop = sid

    def _expire_lost(self, t):
        """Age is measured from the last matched frame; the boundary is inclusive."""
        for tr in self.tracks:
            if tr.state == LOST and t - tr.last > self.lost_frames:
                tr.state = OOCV

    def _open_slot(self, c, f):
        sid = self._new("iop")
        self.slots.setdefault(c, {})[sid] = f.copy()
        return sid

    def _slot_for(self, tr, f):
        """iop_bank: choose the intraoperative ID slot for track tr (class tr.cls, direction feature f)."""
        c, cap = tr.cls, self.p["iop_bank"][tr.cls]
        slots = self.slots.setdefault(c, {})
        live = {o.iop: o for o in self.tracks
                if o is not tr and o.cls == c and o.state in (ACTIVE, LOST, TENTATIVE) and o.iop in slots}
        dist = lambda sid: 1 - float(slots[sid] @ f)
        free = [sid for sid in slots if sid not in live]
        if free:
            best = min(free, key=dist)
            if dist(best) < self.p["rec_thresh"] or len(slots) >= cap:
                return best
        if len(slots) < cap:
            return self._open_slot(c, f)
        lost = [sid for sid, o in live.items() if o.state == LOST]
        if lost:
            best = min(lost, key=dist)
            self._merge(tr, live[best])  # the same tool re-detected within lost_sec: continue all three IDs
            return best
        return self._open_slot(c, f)  # overflow: never share an intraop ID with a live track

    def _migrate_overflow(self):
        """iop_bank: move Active tracks off overflow slots onto a capacity slot that is free / held only by a Lost track."""
        for tr in self.tracks:
            if tr.state != ACTIVE:
                continue
            slots = self.slots.get(tr.cls, {})
            cap_ids = list(slots)[:self.p["iop_bank"][tr.cls]]
            if tr.iop not in slots or tr.iop in cap_ids:
                continue
            holders = {o.iop: o for o in self.tracks
                       if o is not tr and o.cls == tr.cls and o.state in (ACTIVE, LOST, TENTATIVE) and o.iop in cap_ids}
            cands = [sid for sid in cap_ids if sid not in holders or holders[sid].state == LOST]
            if len(cap_ids) > 1:  # multi-instance class: the direction must agree
                cands = [sid for sid in cands if 1 - float(slots[sid] @ tr.feat) < self.p["rec_thresh"]]
            if cands:
                best = min(cands, key=lambda sid: 1 - float(slots[sid] @ tr.feat))
                if best in holders:
                    self._merge(tr, holders[best])
                self._set_slot(tr, best)

    def _assign(self, cost, thresh):
        """Maximum-cardinality, minimum-cost matching over finite edges < thresh.

        Normalize eligible costs to [0, 1]. Each unmatched row costs n+1, more
        than the largest possible total real-edge cost (n), so cardinality takes
        precedence. At fixed cardinality the affine rescaling preserves cost
        order. Put the smaller side on rows to avoid a large square dummy block.
        """
        if cost.size == 0:
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        transposed = cost.shape[0] > cost.shape[1]
        work = cost.T if transposed else cost
        valid = np.isfinite(work) & (work < thresh)
        if not valid.any():
            return [], list(range(cost.shape[0])), list(range(cost.shape[1]))
        values = work[valid].astype(np.float64)
        values /= max(float(np.max(np.abs(values))), 1.0)  # avoid overflow when subtracting extremes
        values -= values.min()
        span = values.max()
        if span > 0:
            values /= span
        n, m = work.shape
        augmented = np.full((n, m + n), float(n + 1))  # enough dummy columns to leave any row unmatched
        augmented[:, :m] = np.inf
        augmented[:, :m][valid] = values
        r, c = linear_sum_assignment(augmented)
        ok = sorted((j, i) if transposed else (i, j) for i, j in zip(r, c) if j < m)
        mi, mj = {i for i, _ in ok}, {j for _, j in ok}
        return ok, [i for i in range(cost.shape[0]) if i not in mi], [j for j in range(cost.shape[1]) if j not in mj]

    def _cls_gate(self, c, tracks, cls):
        """Class mismatch: forbidden, or (class consensus) a penalty of cls_pen."""
        mis = np.array([t.cls for t in tracks])[:, None] != cls[None, :]
        if self.p["cls_pen"] is None:
            c[mis] = np.inf
        else:
            c[mis] += self.p["cls_pen"]
        return c

    def _cost(self, tracks, boxes, feats, cls, conf):
        if not tracks or not len(boxes):
            return np.zeros((len(tracks), len(boxes)))
        tb = np.array([t.box for t in tracks]); tf = np.array([t.feat for t in tracks])
        c = (1 - self.p["w_dir"]) * (1 - iou_matrix(tb, boxes)) + self.p["w_dir"] * (1 - tf @ feats.T) / 2 \
            + self.p["w_conf"] * (1 - conf)[None, :]
        return self._cls_gate(c, tracks, cls)

    def _assoc(self, tracks, boxes, feats, cls, conf, thresh):
        """Association under the configured cue ensemble; returns (matches, unmatched tracks, unmatched detections)."""
        base = self._cost(tracks, boxes, feats, cls, conf)
        if self.p["ensemble"] == "wavg" or base.size == 0:
            return self._assign(base, thresh)
        tb = np.array([t.box for t in tracks]); tf = np.array([t.feat for t in tracks])
        forbid = ~np.isfinite(base)
        iou = iou_matrix(tb, boxes)
        dist = 1 - tf @ feats.T
        ctr = lambda b: np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2], 1)
        cd = np.linalg.norm(ctr(tb)[:, None, :] - ctr(boxes)[None, :, :], axis=2) / DIAG
        wd = self.p["w_dir"]
        voters = ((np.where(iou > 0, 1 - iou, np.inf), (1 - wd) / 2),
                  (np.where(dist < self.p["rec_thresh"], dist, np.inf), wd),
                  (np.where(cd < self.p["ctr_gate"], cd, np.inf), (1 - wd) / 2))
        V = np.zeros_like(base)
        for C, w in voters:
            C = C.copy(); C[forbid] = np.inf
            m, _, _ = self._assign(C, np.inf)
            for i, j in m:
                V[i, j] += w
        if self.p["ensemble"] == "vote":
            cost = np.where((V >= 0.5) & ~forbid, 1 - V + 1e-3 * np.minimum(base, 10), np.inf)
            return self._assign(cost, np.inf)
        cost = (1 - self.p["lam"]) * base + self.p["lam"] * (1 - V)
        return self._assign(cost, thresh)

    def _alphas(self, boxes, conf):
        """Per-detection EMA factor for this frame: None = the fixed ema for all (TRK06-23); else a list with None = no update."""
        p = self.p
        if p["gate_sigma"] is None:
            return None
        sig = p["gate_sigma"]; af = p["ema"] if p["gate_alpha"] is None else p["gate_alpha"]
        ov = iou_matrix(boxes, boxes)
        np.fill_diagonal(ov, 0.0)
        ov[:, conf < p["t_low"]] = 0.0
        busy = ov.max(1) > 0.5 if len(boxes) > 1 else np.zeros(len(boxes), bool)
        out = []
        for j, s in enumerate(conf):
            if s <= sig or busy[j]:
                out.append(None)
                continue
            a = af + (1 - af) * (1 - (float(s) - sig) / (1 - sig))
            out.append(a ** (1.0 / self.fps) if p["ema_sec"] else a)
        return out

    def _a(self, j):
        return self.ema if self._al is None else self._al[j]

    def step(self, t, boxes, conf, cls, feats, warp=None, ops=None):
        p = self.p
        kf = t % self.K == 0  # keyframe: identity decisions allowed (always True unless kf_sec is set)
        self._expire_lost(t)  # expire before a match can reset the last-seen time
        if warp is not None:  # A1 CMC: stored boxes follow the camera
            for tr in self.tracks:
                if tr.state in (ACTIVE, LOST, TENTATIVE):
                    tr.box = warp_boxes(np.asarray(tr.box, dtype=np.float64)[None], warp)[0]
        self._al = self._alphas(boxes, conf)
        op = (lambda j: None) if ops is None else (lambda j: ops[j])
        hi = np.flatnonzero(conf >= p["t_high"]); lo = np.flatnonzero((conf >= p["t_low"]) & (conf < p["t_high"]))
        live = [tr for tr in self.tracks if tr.state in (ACTIVE, LOST)]
        tent = [tr for tr in self.tracks if tr.state == TENTATIVE]

        # 1. first association
        m, u_tr, u_det = self._assoc(live, boxes[hi], feats[hi], cls[hi], conf[hi], p["match_thresh"])
        matched = [(live[i], hi[j]) for i, j in m]
        rest_tr = [live[i] for i in u_tr]; rest_hi = [hi[j] for j in u_det]
        # 2. second association (BYTE): still-active tracks vs low-score detections, IoU only
        if p["second_assoc"] and len(lo):
            act = [tr for tr in rest_tr if tr.state == ACTIVE]
            if act:
                c = self._cls_gate(1 - iou_matrix(np.array([tr.box for tr in act]), boxes[lo]), act, cls[lo])
                if p["op_veto"] is not None and ops is not None:  # A2: operator veto
                    od = ops[lo].argmax(1); pd = ops[lo].max(1)
                    for a_, tr in enumerate(act):
                        if tr.opsum is None or int(tr.opsum.argmax()) == 0:
                            continue
                        c[a_, (od != 0) & (pd > p["op_veto"]) & (od != int(tr.opsum.argmax()))] = np.inf
                m2, _, _ = self._assign(c, 0.5)
                for i, j in m2:
                    matched.append((act[i], lo[j]))
                done = {id(act[i]) for i, _ in m2}
                rest_tr = [tr for tr in rest_tr if id(tr) not in done]
        # 3. tentative tracks vs remaining high-score detections
        rh = np.array(rest_hi, dtype=int)
        m3, u3, u_det3 = self._assoc(tent, boxes[rh], feats[rh], cls[rh], conf[rh], 0.7)
        for i, j in m3:
            matched.append((tent[i], rh[j]))
        if kf:  # between keyframes an unmatched tentative track waits for the next keyframe
            for i in u3:
                tent[i].state = "removed"
        rest_hi = [rh[j] for j in u_det3]

        for tr, j in matched:
            if tr.state == TENTATIVE:
                if kf:  # confirmed only on a keyframe
                    tr.state = ACTIVE
            elif tr.state == LOST:
                tr.state = ACTIVE  # within lost_sec: all three IDs kept
            tr.update(boxes[j], feats[j], t, self._a(j), cls[j], conf[j], op(j))
        if p["cls_pen"] is not None and kf:  # class consensus: after all matches, so a Lost holder below was truly unmatched
            for tr, _ in matched:
                win = max(tr.votes, key=tr.votes.get)
                if win != tr.cls:
                    tr.cls = win
                    if p["iop_bank"] is not None:
                        self._set_slot(tr, self._slot_for(tr, tr.feat))
        # 4. unmatched active tracks become lost
        for tr in rest_tr:
            if tr.state == ACTIVE:
                tr.state = LOST

        cand = [j for j in rest_hi if conf[j] >= p["new_thresh"]] if kf else []  # steps 5-7 on keyframes only
        inactive = [tr for tr in self.tracks if tr.state in (LOST, OOCV, OOB)]
        # 5. class-direction consistency (Eq. 11): same direction, different class ⇒ the old tool left the body
        ev = [int(j) for j in np.flatnonzero(conf >= p["new_thresh"])] if (p["eq11_all"] and kf) else cand
        if ev and inactive:
            D = 1 - np.array([tr.feat for tr in inactive]) @ feats[ev].T
            for a, tr in enumerate(inactive):
                if tr.state != OOB and np.any((D[a] < p["same_dir"]) & (cls[ev] != tr.cls)):
                    tr.state = OOB
        # 6. recovery of inactive (OOCV / OOB, + Lost with rec_lost) tracks by direction + class
        pool = [tr for tr in self.tracks if tr.state in ((LOST, OOCV, OOB) if p["rec_lost"] else (OOCV, OOB))]
        if cand and pool:
            if p["gal_k"] is None:
                c = 1 - np.array([tr.feat for tr in pool]) @ feats[cand].T
            else:  # C2: gallery similarity + operator gate
                c = np.empty((len(pool), len(cand)))
                for a_, tr in enumerate(pool):
                    G = np.array([f for _, f in tr.gal]) if tr.gal else tr.feat[None]
                    S = np.sort(G @ feats[cand].T, axis=0)[::-1]
                    c[a_] = 1 - (S[0] if p["gal_sim"] == "max" else S[:3].mean(0))
                    if ops is not None and tr.opsum is not None and int(tr.opsum.argmax()) != 0:
                        od = ops[cand].argmax(1); pd = ops[cand].max(1)
                        c[a_, (od != 0) & (pd > GAL_OP_P) & (od != int(tr.opsum.argmax()))] = np.inf
            c[np.array([tr.cls for tr in pool])[:, None] != cls[cand][None, :]] = np.inf
            m6, _, u6 = self._assign(c, p["rec_thresh"])
            for i, j in m6:
                tr = pool[i]
                if tr.state == LOST:  # rec_lost: still within lost_sec, re-activated for all perspectives
                    tr.state = ACTIVE
                else:
                    if tr.state == OOB:
                        tr.icorp = self._new("icorp")
                    tr.vis = self._new("vis"); tr.state = ACTIVE
                tr.update(boxes[cand[j]], feats[cand[j]], t, self._a(cand[j]), cls[cand[j]], conf[cand[j]], op(cand[j]))
                if p["iop_bank"] is not None and any(o is not tr and o.cls == tr.cls and o.iop == tr.iop and
                                                     o.state in (ACTIVE, LOST, TENTATIVE) for o in self.tracks):
                    self._set_slot(tr, self._slot_for(tr, feats[cand[j]]))  # its old slot was taken meanwhile
                matched.append((tr, cand[j]))
            cand = [cand[j] for j in u6]
        # 7. new tracks (tentative unless this is the first frame)
        consumed = {int(j) for _, j in matched} | {int(j) for j in cand}
        for j in cand:
            bank = p["iop_bank"] is not None
            ids = (self._new("vis"), self._new("icorp"), -1 if bank else self._new("iop"))
            self.tracks.append(Track(ids, boxes[j], feats[j], cls[j], t, ACTIVE if t == 0 else TENTATIVE, conf[j]))
            self.tracks[-1].add_op(op(j))
            if bank:
                self._set_slot(self.tracks[-1], self._slot_for(self.tracks[-1], feats[j]))
                if t > 0 and self.tracks[-1].state == ACTIVE:  # merged into a Lost track of the same tool
                    matched.append((self.tracks[-1], j))
            if t == 0:
                matched.append((self.tracks[-1], j))
        # 7b. bank-guided birth from leftover low/mid-confidence detections
        if p["iop_bank"] is not None and p["birth_conf"] is not None and kf:
            consumed |= {int(j) for _, j in matched}
            left = [j for j in np.argsort(-conf) if int(j) not in consumed and p["birth_conf"] <= conf[j] < p["new_thresh"]]
            for j in left:
                c = int(cls[j]); slots = self.slots.get(c, {})
                held = {o.iop for o in self.tracks if o.cls == c and o.state in (ACTIVE, LOST, TENTATIVE)}
                free = [sid for sid in slots if sid not in held and 1 - float(slots[sid] @ feats[j]) < p["rec_thresh"]]
                if not free:
                    continue
                sid = min(free, key=lambda x: 1 - float(slots[x] @ feats[j]))
                prev = [o for o in self.tracks if o.cls == c and o.iop == sid and o.state in (OOCV, OOB)]
                if prev:
                    tr = max(prev, key=lambda o: o.last)
                    if tr.state == OOB:
                        tr.icorp = self._new("icorp")
                    tr.vis = self._new("vis"); tr.state = ACTIVE
                    tr.update(boxes[j], feats[j], t, self._a(j), cls[j], conf[j], op(j))
                else:
                    tr = Track((self._new("vis"), self._new("icorp"), sid), boxes[j], feats[j], c, t, ACTIVE, conf[j])
                    tr.add_op(op(j))
                    self.tracks.append(tr)
                matched.append((tr, j)); consumed.add(int(j))
        # 8. state updates
        self._expire_lost(t)  # also handle tracks that became Lost during this step
        self.tracks = [tr for tr in self.tracks if tr.state != "removed"]
        if p["iop_bank"] is not None and kf:
            self._migrate_overflow()
            self.tracks = [tr for tr in self.tracks if tr.state != "removed"]
        if p["iop_bank"] is not None:  # slot prototypes follow their holders' direction features
            for tr, j in matched:
                sl = self.slots.get(tr.cls, {})
                a = self._a(j)
                if tr.iop in sl and tr.state != TENTATIVE and a is not None:
                    v = a * sl[tr.iop] + (1 - a) * feats[j]
                    sl[tr.iop] = v / max(np.linalg.norm(v), 1e-9)
        if p["gal_k"] is not None:  # C2: galleries take this frame's good-quality detections
            ov = iou_matrix(boxes, boxes); np.fill_diagonal(ov, 0.0); ov[:, conf < p["t_low"]] = 0.0
            for tr, j in matched:
                if conf[j] >= p["t_high"] and (len(boxes) < 2 or ov[j].max() <= 0.5):
                    tr.gal.append((float(conf[j]), feats[j]))
                    if len(tr.gal) > p["gal_k"]:
                        tr.gal.sort(key=lambda x: -x[0]); tr.gal.pop()
        for tr, j in matched:
            if tr.state == ACTIVE:
                self.history.append((t, tr.vis, tr.icorp, tr.iop, *boxes[j], conf[j]))
                self.hist_j.append(int(j))

    def outputs(self, fps, h=None):
        """History (or h, the history after offline stitching) plus linear interpolation over a visibility track's
        gaps ≤ interp_sec."""
        if h is None:
            h = np.array(self.history, dtype=np.float64).reshape(-1, 9)
        gsi = self.p["gsi_gap"] is not None
        max_gap = (self.p["gsi_gap"] if gsi else self.p["interp_sec"]) * fps
        extra = []
        if max_gap >= 1 and len(h):
            # a filled frame must not reuse an intracorp / intraop ID present in that frame (possible after stitching
            # joins a track's pieces around another piece of the same tool; step 18 fix, a no-op for every earlier run)
            used = {(int(r[0]), k, r[k]) for r in h for k in (2, 3)}
            for vis in np.unique(h[:, 1]):
                r = h[h[:, 1] == vis]; r = r[np.argsort(r[:, 0])]
                for a, b in zip(r[:-1], r[1:]):
                    gap = b[0] - a[0]
                    if 1 < gap <= max_gap + 1:
                        for t in range(int(a[0]) + 1, int(b[0])):
                            if (t, 2, a[2]) in used or (t, 3, a[3]) in used:
                                continue
                            used |= {(t, 2, a[2]), (t, 3, a[3])}
                            w = (t - a[0]) / gap
                            extra.append([t, *a[1:4], *((1 - w) * a[4:8] + w * b[4:8]), min(a[8], b[8])])
        out = np.vstack([h, np.array(extra).reshape(-1, 9)]) if extra else h
        if gsi and len(out):  # A5a: Gaussian-process smoothing of each visibility track (x, y, w, h as in StrongSORT)
            out = out[np.lexsort((out[:, 0], out[:, 1]))]
            for vis in np.unique(out[:, 1]):
                k = np.flatnonzero(out[:, 1] == vis)
                if len(k) < 2:
                    continue
                b = out[k, 4:8]
                tlwh = np.stack([b[:, 0], b[:, 1], b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)
                sm = gsi_smooth(out[k, 0], tlwh, fps)
                out[k, 4:8] = np.stack([sm[:, 0], sm[:, 1], sm[:, 0] + sm[:, 2], sm[:, 1] + sm[:, 3]], 1)
        return out
