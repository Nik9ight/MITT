"""Padded tool crops for the direction estimator ("image slicing and padding", SurgiTrack §4.3.1).

GT boxes cover the tool tip; the shaft, which points back to the trocar (the tool's originating direction),
usually lies outside the box. Padding the crop with surrounding pixels exposes it. The paper does not give the
padding amount, so `pad` is a parameter: the fraction of the box's width/height added on EACH side.
Where the padded window leaves the frame, the missing area is zero-filled, as the paper specifies.
"""
import numpy as np


def padded_crop(img, box, pad, W=None, H=None):
    """img: HxWx3 uint8. box: normalized tlwh (x, y, w, h) as in the CholecTrack20 JSON.
    Returns the crop (uint8), zero-filled where the padded window falls outside the frame."""
    H = H or img.shape[0]
    W = W or img.shape[1]
    x, y, w, h = box
    x0, y0 = (x - pad * w) * W, (y - pad * h) * H
    x1, y1 = (x + w + pad * w) * W, (y + h + pad * h) * H
    x0, y0, x1, y1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    out = np.zeros((max(y1 - y0, 1), max(x1 - x0, 1), 3), np.uint8)
    sx0, sy0, sx1, sy1 = max(x0, 0), max(y0, 0), min(x1, img.shape[1]), min(y1, img.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return out


def box_geom(box):
    """8-d geometry of a normalized tlwh box: centre x/y, width, height, and contact with the left/top/right/bottom frame
    border. Used to condition the direction estimator on where the box is (the paper's P(θ | B))."""
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2, w, h, float(x <= 0.005), float(y <= 0.005), float(x + w >= 0.995),
                     float(y + h >= 0.995)], np.float32)
