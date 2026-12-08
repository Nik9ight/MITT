"""SurgiTrack direction estimator (paper §4.3.2–4.3.3, Fig. 3b).

EfficientNet-B0 features -> attention A = softmax(K Qᵀ / √d) V  (Eq. 2) -> direction feature -> operator head (Eq. 3).
Our reading of Eq. 2, since the paper gives no shapes:
  K = 1x1-conv projection of the 7x7 EfficientNet feature map -> 49 "box feature" tokens of size d
  Q = n_dir learnable direction vectors (d each)
  V = n_dir learnable direction priors (d each)
  softmax over the n_dir directions for every token, i.e. P(θ | B) per location; tokens are mean-pooled into the
  direction feature (size d). The per-token attention is returned as the "attention map" of Fig. 3b.
Operator head: linear on [direction feature, one-hot tool class] -> 4 operators (null, MSLH, ASRH, MSRH).
Optional geom=True (DIR03+): the box's 8-d geometry (crops.box_geom) is embedded and added to every key token, so the
direction posterior is conditioned on where the box is in the frame. geom=False reproduces DIR01 exactly.
attn="image" (DIR05, step 25): the paper's wording, Q, K and V all "from the input images using CNN layers": Q and V are 1x1-conv
projections of the same 7x7 map as K, A = softmax(K Q^T / sqrt(d)) V over the 49 tokens (49 x d), and the feature is the mean of
its rows. With attn="global" (default; DIR01-04) every feature is a convex combination of 8 fixed vectors (step 23: DIR02 ~3-d).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

N_CLS, N_OPS = 7, 4


class DirectionEstimator(nn.Module):
    def __init__(self, n_dir=8, d=256, pretrained=True, geom=False, attn="global"):
        super().__init__()
        assert attn in ("global", "image")
        self.geom, self.attn = geom, attn
        if geom:
            self.g_proj = nn.Sequential(nn.Linear(8, d), nn.ReLU(), nn.Linear(d, d))
        w = torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = torchvision.models.efficientnet_b0(weights=w).features  # B x 1280 x 7 x 7 at 224
        self.k_proj = nn.Conv2d(1280, d, 1)
        if attn == "image":  # DIR05: image-dependent queries and values (state-dict keys of DIR01-04 unchanged otherwise)
            self.q_proj = nn.Conv2d(1280, d, 1)
            self.v_proj = nn.Conv2d(1280, d, 1)
        else:
            self.q = nn.Parameter(torch.randn(n_dir, d) / math.sqrt(d))
            self.v = nn.Parameter(torch.randn(n_dir, d) / math.sqrt(d))
        self.op_head = nn.Linear(d + N_CLS, N_OPS)
        self.d = d

    def forward(self, x, cls, g=None):
        fmap = self.backbone(x)
        k = self.k_proj(fmap).flatten(2).transpose(1, 2)                     # B x 49 x d
        if self.geom:
            k = k + self.g_proj(g)[:, None, :]
        if self.attn == "image":
            q = self.q_proj(fmap).flatten(2).transpose(1, 2)                 # B x 49 x d
            v = self.v_proj(fmap).flatten(2).transpose(1, 2)                 # B x 49 x d
            attn = torch.softmax(k @ q.transpose(1, 2) / math.sqrt(self.d), dim=-1)   # B x 49 x 49
            feat = (attn @ v).mean(1)                                        # B x d  direction feature
        else:
            attn = torch.softmax(k @ self.q.t() / math.sqrt(self.d), dim=-1)  # B x 49 x n_dir
            feat = (attn @ self.v).mean(1)                                   # B x d  direction feature
        logits = self.op_head(torch.cat([feat, F.one_hot(cls, N_CLS).to(feat.dtype)], 1))
        return logits, feat, attn
