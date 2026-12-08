"""Evaluate a trained direction estimator's operator prediction on the TEST split (paper Table 3 analogue).

Test ships mp4 only: annotated frames are decoded and resized to the JSON's 854x480 (VID111/VID92 are 1920x1080)
so crops match training. Uses GT boxes, like Table 3 (operator prediction quality, not detection).
Reports grasper AP per operator and mAP, plus accuracy over all classes.
Usage: python eval_direction_test.py <run_name> [--weights best.pt]
"""
import argparse, json, sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from crops import box_geom, padded_crop  # noqa: E402
from direction_model import DirectionEstimator  # noqa: E402
from train_direction import GRASPER, MEAN, STD, grasper_ap, letterbox  # noqa: E402

ROOT = paths.DATA / "Testing"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--weights", default="best.pt")
    a = ap.parse_args()
    run = paths.DIR / a.run
    cfg = json.load(open(run / "config.json"))
    model = DirectionEstimator(pretrained=False, geom=cfg.get("geom", False), attn=cfg.get("attn", "global")).cuda().eval()
    model.load_state_dict(torch.load(run / a.weights, map_location="cuda"))
    mean, std = torch.tensor(MEAN).view(1, 3, 1, 1).cuda(), torch.tensor(STD).view(1, 3, 1, 1).cuda()

    P, C, O, V, F, T, FR = [], [], [], [], [], [], []

    def flush(buf):
        x = torch.from_numpy(np.stack([b[0] for b in buf])).cuda().permute(0, 3, 1, 2).float() / 255
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            g = torch.from_numpy(np.stack([b[6] for b in buf])).cuda()
            logits, feat, _ = model((x - mean) / std, torch.tensor([b[1] for b in buf]).cuda(), g)
        P.append(torch.softmax(logits.float(), 1).cpu().numpy()); F.append(feat.float().cpu().numpy())
        C.extend(b[1] for b in buf); O.extend(b[2] for b in buf); V.extend(b[3] for b in buf)
        T.extend(b[4] for b in buf); FR.extend(b[5] for b in buf)

    for vdir in sorted(p for p in ROOT.iterdir() if p.name.startswith("VID")):
        anns = json.load(open(vdir / f"{vdir.name}.json"))["annotations"]
        want = {int(k) for k in anns}
        cap, idx, buf = cv2.VideoCapture(str(vdir / f"{vdir.name}.mp4")), 0, []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            if idx in want:
                if fr.shape[:2] != (480, 854):
                    fr = cv2.resize(fr, (854, 480), interpolation=cv2.INTER_AREA)
                rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
                for o in anns[str(idx)]:
                    c = padded_crop(rgb, o["tool_bbox"], cfg["pad"])
                    c = letterbox(c) if cfg["resize"] == "letterbox" else cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA)
                    buf.append((c, o["instrument"], o["operator"], vdir.name, o["intraoperative_track"], idx, box_geom(o["tool_bbox"])))
                    if len(buf) == 128:
                        flush(buf); buf = []
            idx += 1
        if buf:
            flush(buf)
        print(f"  {vdir.name} done", flush=True)

    P, C, O = np.concatenate(P), np.array(C), np.array(O)
    aps, mAP = grasper_ap(P, C, O)
    res = dict(run=a.run, weights=a.weights, n_boxes=len(O), n_grasper=int((C == GRASPER).sum()), grasper_mAP=mAP,
               **{f"AP_{k}": v for k, v in aps.items()}, acc_all=float((P.argmax(1) == O).mean()),
               acc_grasper=float((P.argmax(1) == O)[C == GRASPER].mean()))
    json.dump(res, open(run / f"test_{Path(a.weights).stem}.json", "w"), indent=1)
    np.savez(run / f"test_{Path(a.weights).stem}_preds.npz", probs=P, cls=C, op=O, video=np.array(V),
             feat=np.concatenate(F), track=np.array(T), frame=np.array(FR))
    print(f"TEST grasper mAP {mAP * 100:.1f} (MSLH {aps['MSLH'] * 100:.1f} ASRH {aps['ASRH'] * 100:.1f} "
          f"MSRH {aps['MSRH'] * 100:.1f}) | acc all {res['acc_all'] * 100:.1f} grasper {res['acc_grasper'] * 100:.1f} | "
          f"{res['n_boxes']} boxes ({res['n_grasper']} grasper)")
    print("paper Table 3 FSL: MSLH 97.5 ASRH 93.0 MSRH 53.0 mAP 81.2")


if __name__ == "__main__":
    main()
