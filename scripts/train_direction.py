"""Train the SurgiTrack direction estimator, fully supervised on operator labels (paper §4.3.4, FSL).

Data: corrected train/val labels via labels.py (VID30 frames + VID31.json; VID31 excluded), crops cut on the fly
from the 1 fps PNGs with crops.padded_crop and letterboxed to 224x224. Nothing is written to the dataset.
Loss: class-weighted cross-entropy over 4 operators (weights = inverse train frequency).
Optimiser per Table 2: Adam, lr 3e-4, weight decay 1e-5, batch 32, plateau LR decay; up to 132 epochs.
Selection: best val grasper operator mAP (Table 3's metric: AP over MSLH / ASRH / MSRH on grasper boxes).

No horizontal/vertical flips: they would turn a left-entering tool into a right-entering one (wrong label).
On CUDA out-of-memory the run stops and says so. It does NOT lower the batch size or change anything else.

Step 30 (EXPERIMENT_PLAN v2 Phase B) options, all off by default (DIR01-05 unchanged):
  --supcon L  (B2) adds L x supervised-contrastive loss (temperature --tau, 0.07) on the L2-normalised direction feature.
              Positives: crops of the same (video, intraoperative track) in the batch. Pairs from different videos with the same
              class and operator are excluded (neither positive nor negative): pushing them apart would teach video identity.
              Every other pair is a negative (same-video other tracks; cross-video other class / operator).
  --gfz       (B3) gradual-freezing fine-tuning (Davila et al., arXiv:2510.15372, Algorithm 1, block-wise): 3 epochs of linear
              probing (EfficientNet backbone frozen, new layers trained), then everything unfrozen; after every epoch each
              parameter tensor's relative gradient norm RGN = mean_step ||g|| / ||w|| sets its learning rate to
              base x RGN / max RGN (auto-RGN), and the backbone block (EfficientNet features[0..8]) with the lowest mean RGN is
              frozen (weights and BN statistics), keeping at least one block trainable. The base LR follows the same plateau
              rule as DIR02 (x0.1 after 5 epochs without a val gain); early stopping and model selection are unchanged.
  --seed, --resume (ckpt.pt, saved every epoch), done.json when finished, --limit (smoke tests only).
"""
import argparse, csv, json, sys, time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import v2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from crops import box_geom, padded_crop  # noqa: E402
from direction_model import DirectionEstimator  # noqa: E402
from labels import DATA_ROOT, load_labels, videos  # noqa: E402

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
GRASPER, OPS = 0, {1: "MSLH", 2: "ASRH", 3: "MSRH"}


def samples(split):
    out = []
    for vi, vd in enumerate(videos(DATA_ROOT / split)):
        for k, objs in load_labels(vd)["annotations"].items():
            png = vd / "Frames" / f"{int(k):06d}.png"
            for o in objs:
                if o["tool_bbox"][2] <= 0 or o["tool_bbox"][3] <= 0:  # the one unlocalized sentinel box
                    continue
                out.append((str(png), tuple(o["tool_bbox"]), o["instrument"], o["operator"], vi, o["intraoperative_track"]))
    return out


def letterbox(img, size=224):
    h, w = img.shape[:2]
    s = size / max(h, w)
    r = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 3), np.uint8)
    y0, x0 = (size - r.shape[0]) // 2, (size - r.shape[1]) // 2
    out[y0:y0 + r.shape[0], x0:x0 + r.shape[1]] = r
    return out


class Crops(Dataset):
    def __init__(self, items, pad, train, resize):
        self.items, self.pad, self.resize = items, pad, resize
        aug = [v2.ColorJitter(0.2, 0.2, 0.2, 0.02),
               v2.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.9, 1.1))] if train else []
        self.tf = v2.Compose([v2.ToImage(), *aug, v2.ToDtype(torch.float32, scale=True), v2.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, box, cls, op, vid, iop = self.items[i]
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        c = padded_crop(img, box, self.pad)
        c = letterbox(c) if self.resize == "letterbox" else cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA)
        return self.tf(c), cls, op, torch.from_numpy(box_geom(box)), vid, iop


def grasper_ap(probs, cls, ops):
    from sklearn.metrics import average_precision_score
    m = cls == GRASPER
    aps = {OPS[o]: float(average_precision_score(ops[m] == o, probs[m, o])) for o in OPS}
    return aps, float(np.mean(list(aps.values())))


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    P, C, O = [], [], []
    for x, c, o, g, *_ in loader:
        with torch.autocast("cuda", dtype=torch.float16):
            logits, _, _ = model(x.to(dev, non_blocking=True), c.to(dev), g.to(dev))
        P.append(torch.softmax(logits.float(), 1).cpu()); C.append(c); O.append(o)
    P, C, O = torch.cat(P).numpy(), torch.cat(C).numpy(), torch.cat(O).numpy()
    aps, mAP = grasper_ap(P, C, O)
    return dict(grasper_mAP=mAP, **{f"AP_{k}": v for k, v in aps.items()},
                acc_all=float((P.argmax(1) == O).mean()), acc_grasper=float((P.argmax(1) == O)[C == GRASPER].mean()))


def supcon_loss(feat, cls, op, vid, iop, tau):
    """Supervised contrastive loss (B2); see the module docstring for positives / exclusions. Anchors without a positive in
    the batch are skipped."""
    z = F.normalize(feat.float(), dim=1)
    sim = z @ z.t() / tau
    n = len(z)
    eye = torch.eye(n, dtype=torch.bool, device=z.device)
    pos = (vid[:, None] == vid[None]) & (iop[:, None] == iop[None]) & ~eye
    excl = (vid[:, None] != vid[None]) & (cls[:, None] == cls[None]) & (op[:, None] == op[None])
    logden = torch.logsumexp(sim.masked_fill(eye | excl, -1e9), dim=1, keepdim=True)
    npos = pos.sum(1)
    has = npos > 0
    if not bool(has.any()):
        return sim.sum() * 0.0, 0
    loss = -((sim - logden) * pos).sum(1)[has] / npos[has]
    return loss.mean(), int(has.sum())


class GFz:
    """B3 gradual freezing (block-wise) with auto-RGN learning rates; see the module docstring."""
    PROBE = 3

    def __init__(self, model, lr):
        self.model, self.base = model, lr
        self.blocks = list(model.backbone.children())  # EfficientNet-B0 features[0..8]
        self.block_of = {id(p): b for b, m in enumerate(self.blocks) for p in m.parameters()}
        self.params = [p for p in model.parameters()]
        self.scale = [1.0] * len(self.params)
        self.frozen = set()
        self.gsum = None; self.steps = 0
        self.best, self.bad = -1.0, 0

    def groups(self):
        return [{"params": [p], "lr": self.base} for p in self.params]

    def start_epoch(self, ep, opt):
        probing = ep <= self.PROBE
        for b, m in enumerate(self.blocks):
            train_it = not probing and b not in self.frozen
            for p in m.parameters():
                p.requires_grad_(train_it)
            if not train_it:
                m.eval()  # frozen block: BN statistics frozen too (model.train() is called before this)
        for g, sc in zip(opt.param_groups, self.scale):
            g["lr"] = self.base * sc
        self.gsum = torch.zeros(len(self.params), device=self.params[0].device); self.steps = 0

    @torch.no_grad()
    def after_backward(self, scaler):
        idx = [i for i, p in enumerate(self.params) if p.grad is not None]
        if idx:
            norms = torch.stack(torch._foreach_norm([self.params[i].grad.float() for i in idx]))
            self.gsum[idx] += torch.nan_to_num(norms, nan=0.0, posinf=0.0) / scaler.get_scale()  # AMP-scaled grads; skipped steps add 0
        self.steps += 1

    @torch.no_grad()
    def end_epoch(self, ep, val_metric, say):
        if val_metric > self.best * (1 + 1e-4):  # DIR02's plateau rule (ReduceLROnPlateau max / 0.1 / patience 5)
            self.best, self.bad = val_metric, 0
        else:
            self.bad += 1
            if self.bad > 5:
                self.base *= 0.1; self.bad = 0
        if ep < self.PROBE:
            return
        gs = self.gsum.tolist()
        rgn = [(gs[i] / max(self.steps, 1)) / max(float(p.norm()), 1e-12) if gs[i] > 0 else 0.0
               for i, p in enumerate(self.params)]
        mx = max(rgn) if max(rgn) > 0 else 1.0
        self.scale = [r / mx if r > 0 else s for r, s in zip(rgn, self.scale)]
        if ep == self.PROBE:
            say(f"  GFz: linear probing done after epoch {ep}; unfreezing the backbone")
            return
        live = [b for b in range(len(self.blocks)) if b not in self.frozen]
        if len(live) > 1:
            imp = {b: float(np.mean([rgn[i] for i, p in enumerate(self.params) if self.block_of.get(id(p)) == b])) for b in live}
            low = min(live, key=lambda b: imp[b])
            self.frozen.add(low)
            say(f"  GFz: froze backbone block {low} (mean RGN {imp[low]:.2e}); frozen {sorted(self.frozen)}; base lr {self.base:.1e}")

    def state(self):
        return dict(base=self.base, scale=self.scale, frozen=sorted(self.frozen), best=self.best, bad=self.bad)

    def load(self, st):
        self.base, self.scale, self.frozen, self.best, self.bad = st["base"], st["scale"], set(st["frozen"]), st["best"], st["bad"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="experiment folder under experiments/dir/, e.g. DIR02_<description>")
    ap.add_argument("--pad", type=float, default=0.5)
    ap.add_argument("--resize", choices=["letterbox", "stretch"], default="letterbox")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=132)
    ap.add_argument("--patience", type=int, default=20, help="early stop on val grasper mAP")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--balance", choices=["global", "within_class"], default="global",
                    help="global = inverse operator frequency over all classes (DIR01); within_class = per (class, operator), capped")
    ap.add_argument("--weight-cap", type=float, default=10.0)
    ap.add_argument("--geom", action="store_true", help="condition the attention keys on box geometry (DIR03+)")
    ap.add_argument("--attn", choices=["global", "image"], default="global",
                    help="global = 8 learned Q/V vectors (DIR01-04); image = Q/K/V all projected from the image (DIR05, step 25)")
    ap.add_argument("--supcon", type=float, default=0.0, help="B2: weight of the supervised contrastive loss (0 = off)")
    ap.add_argument("--tau", type=float, default=0.07, help="B2: SupCon temperature")
    ap.add_argument("--gfz", action="store_true", help="B3: gradual-freezing fine-tuning with auto-RGN learning rates")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="continue from <run>/ckpt.pt")
    ap.add_argument("--limit", type=int, default=0, help="smoke tests only: use the first N train / val crops")
    a = ap.parse_args()

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = paths.DIR / a.name
    if (out / "done.json").exists():
        print(f"{a.name}: already finished (done.json); nothing to do", flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    if not a.resume:
        json.dump(vars(a), open(out / "config.json", "w"), indent=1)
    log = open(out / "train.log", "a")

    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    tr, va = samples("Training"), samples("Validation")
    if a.limit:
        rng = np.random.default_rng(0)
        tr = [tr[i] for i in rng.choice(len(tr), min(a.limit, len(tr)), replace=False)]
        va = [va[i] for i in rng.choice(len(va), min(a.limit, len(va)), replace=False)]
    freq = np.bincount([s[3] for s in tr], minlength=4).astype(float)
    if a.balance == "global":   # DIR01: one weight per operator, over all classes
        W = np.tile(freq.sum() / (4 * freq), (7, 1))
    else:                       # per (class, operator), inverse frequency within the class, capped
        n = np.zeros((7, 4))
        for s_ in tr:
            n[s_[2], s_[3]] += 1
        W = np.zeros((7, 4))
        for c_ in range(7):
            present = n[c_] > 0
            W[c_, present] = n[c_].sum() / (present.sum() * n[c_, present])
        W = np.minimum(W, a.weight_cap)
    weights = torch.tensor(W, dtype=torch.float32)
    say(f"train {len(tr)} crops, val {len(va)} crops | operator freq {freq.astype(int).tolist()} | balance {a.balance}")
    say("loss weight per (class, operator) [null, MSLH, ASRH, MSRH]:\n" + "\n".join(
        f"  class {c_}: {np.round(W[c_], 3).tolist()}" for c_ in range(7)))

    dl_tr = DataLoader(Crops(tr, a.pad, True, a.resize), batch_size=a.batch, shuffle=True, num_workers=a.workers,
                       pin_memory=True, persistent_workers=True, drop_last=True)
    dl_va = DataLoader(Crops(va, a.pad, False, a.resize), batch_size=64, shuffle=False, num_workers=a.workers,
                       pin_memory=True, persistent_workers=True)
    dev = torch.device("cuda")
    model = DirectionEstimator(geom=a.geom, attn=a.attn).to(dev)
    gfz = GFz(model, a.lr) if a.gfz else None
    opt = torch.optim.Adam(gfz.groups() if gfz else model.parameters(), lr=a.lr, weight_decay=1e-5)
    sched = None if gfz else torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.1, patience=5)
    crit = nn.CrossEntropyLoss(reduction="none")
    Wd = weights.to(dev)
    scaler = torch.amp.GradScaler()
    say(f"model params {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | batch {a.batch} | pad {a.pad} | {a.resize} | geom {a.geom} | attn {a.attn}"
        f" | supcon {a.supcon} (tau {a.tau}) | gfz {a.gfz} | seed {a.seed}")

    fields = ["epoch", "train_loss", "supcon", "lr", "grasper_mAP", "AP_MSLH", "AP_ASRH", "AP_MSRH", "acc_all", "acc_grasper", "sec"]
    best, since, ep0 = -1.0, 0, 1
    if a.resume and (out / "ckpt.pt").exists():
        ck = torch.load(out / "ckpt.pt", map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); scaler.load_state_dict(ck["scaler"])
        if sched is not None:
            sched.load_state_dict(ck["sched"])
        if gfz is not None:
            gfz.load(ck["gfz"])
        best, since, ep0 = ck["best"], ck["since"], ck["epoch"] + 1
        torch.set_rng_state(ck["rng"].cpu()); np.random.set_state(ck["np_rng"])
        say(f"resumed after epoch {ck['epoch']} (best {best * 100:.1f}, {since} epochs without gain); not bit-exact")
    new_csv = not (a.resume and (out / "metrics.csv").exists())
    wr = csv.DictWriter(open(out / "metrics.csv", "w" if new_csv else "a", newline=""), fieldnames=fields)
    if new_csv:
        wr.writeheader()
    t_start = time.time()
    try:
        for ep in range(ep0, a.epochs + 1):
            if since >= a.patience:
                break
            model.train(); t0 = time.time(); tot = n = 0; sc_tot = 0.0
            if gfz is not None:
                gfz.start_epoch(ep, opt)
            for x, c, o, g, vid, iop in dl_tr:
                x, c, o, g = x.to(dev, non_blocking=True), c.to(dev), o.to(dev), g.to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    logits, feat, _ = model(x, c, g)
                w = Wd[c, o]
                loss = (crit(logits.float(), o) * w).sum() / w.sum()  # == weighted CE mean, as nn.CrossEntropyLoss(weight)
                if a.supcon > 0:
                    sl, _ = supcon_loss(feat, c, o, vid.to(dev), iop.to(dev), a.tau)
                    loss = loss + a.supcon * sl
                    sc_tot += sl.item() * len(o)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                if gfz is not None:
                    gfz.after_backward(scaler)
                scaler.step(opt); scaler.update()
                tot += loss.item() * len(o); n += len(o)
            m = evaluate(model, dl_va, dev)
            if sched is not None:
                sched.step(m["grasper_mAP"])
            else:
                gfz.end_epoch(ep, m["grasper_mAP"], say)
            row = dict(epoch=ep, train_loss=tot / n, supcon=sc_tot / n, lr=gfz.base if gfz else opt.param_groups[0]["lr"],
                       sec=round(time.time() - t0, 1), **m)
            wr.writerow(row)
            say(f"ep {ep:3d} loss {tot / n:.4f} | val grasper mAP {m['grasper_mAP'] * 100:5.1f} "
                f"(MSLH {m['AP_MSLH'] * 100:5.1f} ASRH {m['AP_ASRH'] * 100:5.1f} MSRH {m['AP_MSRH'] * 100:5.1f}) "
                f"acc all {m['acc_all'] * 100:5.1f} | lr {row['lr']:.1e} | {row['sec']:.0f}s | GPU peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
            torch.save(model.state_dict(), out / "last.pt")
            if m["grasper_mAP"] > best:
                best, since = m["grasper_mAP"], 0
                torch.save(model.state_dict(), out / "best.pt")
            else:
                since += 1
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                            sched=sched.state_dict() if sched is not None else None, gfz=gfz.state() if gfz else None,
                            best=best, since=since, epoch=ep, rng=torch.get_rng_state(), np_rng=np.random.get_state()),
                       out / "ckpt.pt")
            if since >= a.patience:
                say(f"early stop: no val improvement for {a.patience} epochs; best grasper mAP {best * 100:.1f}")
                break
    except torch.cuda.OutOfMemoryError as e:
        say(f"OUT OF MEMORY at batch {a.batch} (pad {a.pad}, {a.resize}). Stopping without changing any setting, "
            f"as instructed. Details: {str(e).splitlines()[0]}")
        sys.exit(3)
    say(f"done. best val grasper mAP {best * 100:.1f} -> {out / 'best.pt'}")
    json.dump(dict(name=a.name, seed=a.seed, supcon=a.supcon, gfz=a.gfz, best_val_grasper_mAP=best,
                   hours_this_session=round((time.time() - t_start) / 3600, 3), finished=time.strftime("%Y-%m-%dT%H:%M:%S")),
              open(out / "done.json", "w"), indent=1)


if __name__ == "__main__":
    main()
