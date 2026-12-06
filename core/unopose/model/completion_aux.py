"""
Complete-shape auxiliary loss on the coarse stage (docs/experiments/coarse_matching.md#e-completion_aux).

The coarse matcher is trained only to match visible points.  This adds a training-only head that predicts the object's complete shape
(512 points) from the last coarse transformer block's per-point features of one side, supervised with points sampled on the full MegaPose
mesh in that side's frame (core/unopose/provider/pfoneref_training_dataset_v2_tar_shape.py), so the features that are matched must carry the
unseen side.  The head is not used at inference (cost unchanged).

Lessons from the frozen-feature probe (docs/experiments/reference_synthesis.md#e-shape_head):
  - the features are ~50x larger than the centred coordinates; concatenated, they drowned the coordinates -> coordinates and LayerNorm-ed
    features get separate input projections, summed;
  - the loss sits on the post-transformer features (the ones matched): earlier input-feature gains were erased by the transformer.

cfg keys of coarse_point_matching (all off by default = the original training):
  completion_weight   lambda of the Chamfer loss (0 = off, no head is built)
  completion_sides    "both" (reference and query, default) or "ref"
"""
import torch
import torch.nn as nn

M_OUT = 512


class CompletionHead(nn.Module):
    def __init__(self, d_feat, m_out=M_OUT, w=256):
        super().__init__()
        self.inp_p = nn.Linear(3, w)
        self.inp_f = nn.Sequential(nn.LayerNorm(d_feat), nn.Linear(d_feat, w))
        self.enc = nn.Sequential(nn.ReLU(), nn.Linear(w, w), nn.ReLU(), nn.Linear(w, w))
        self.dec = nn.Sequential(nn.Linear(2 * w, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, m_out * 3))
        self.m_out = m_out

    def forward(self, p, f):
        """p (B,n,3) sparse points / radius, f (B,n,d) their features -> (B,m_out,3) in the same frame"""
        c = p.mean(1, keepdim=True)
        h = self.enc(self.inp_p(p - c) + self.inp_f(f))
        g = torch.cat([h.max(1)[0], h.mean(1)], -1)
        return self.dec(g).view(-1, self.m_out, 3) + c


def chamfer(a, b):
    """symmetric L2 Chamfer, mean over points -> (B,)"""
    d = torch.cdist(a, b)
    return 0.5 * (d.min(2)[0].mean(1) + d.min(1)[0].mean(1))


def completion_loss(head, end_points, p1, f1, p2, f2, radius, weight, sides="both"):
    """p1/f1 query, p2/f2 reference (sparse points / radius and last-block features without the background token).
    Targets end_points['full_query'] / ['full_ref'] in metres in the frames of pts / tem1_pts; end_points['full_ok'] masks objects without a mesh."""
    r = radius.reshape(-1, 1, 1) + 1e-6
    ok = end_points["full_ok"].float().reshape(-1)
    terms = [("ref", p2, f2, end_points["full_ref"])]
    if sides == "both":
        terms.append(("query", p1, f1, end_points["full_query"]))
    total = 0
    for name, p, f, full in terms:
        cd = chamfer(head(p.float(), f.float()), full.float() / r)
        end_points[f"coarse_completion_cd_{name}"] = cd.detach()
        total = total + cd
    end_points["coarse_completion_loss"] = weight * total * ok
    return end_points
