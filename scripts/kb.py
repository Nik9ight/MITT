"""Domain knowledge learned from the TRAINING labels only (never from val/test), used by optional tracker components.

intraop_capacity(): per class, the maximum number of distinct intraoperative IDs in any training video. On CholecTrack20
this is [3, 1, 1, 1, 1, 1, 1] (grasper 3, every other class 1). It equals the maximum number of simultaneous
instances per class, and is the paper's §4.5 "maximum instance constraint" (RESEARCH_LOG §6, step 6).
"""
from collections import defaultdict

from labels import DATA_ROOT, load_labels, videos

N_CLS = 7


def intraop_capacity(split="Training"):
    cap = [0] * N_CLS
    for vd in videos(DATA_ROOT / split):
        ids = defaultdict(set)
        for objs in load_labels(vd)["annotations"].values():
            for o in objs:
                ids[o["instrument"]].add(o["intraoperative_track"])
        for c in range(N_CLS):
            cap[c] = max(cap[c], len(ids[c]))
    return cap


if __name__ == "__main__":
    print("intraop capacity from training labels:", intraop_capacity())
