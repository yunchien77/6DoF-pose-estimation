#!/usr/bin/env python3
"""
Check of the complete-shape targets (scripts/data/build_megapose_shape_points.py, core/unopose/provider/pfoneref_training_dataset_v2_tar_shape.py):
on real training samples, the visible points must lie on the mesh points in both frames.
Prints, per dataset type, the median over samples of the median distance (mm) visible point -> nearest target point, for the reference
(tem1_pts vs full_ref) and the query (pts vs full_query), and the share of samples above 10 mm.  With 1024 target points the spacing alone
gives a few mm on a 0.2 m object.
Usage: PYTHONPATH=. python scripts/data/check_megapose_shape_points.py [n_samples]
"""
import sys
from pathlib import Path

import numpy as np
from detectron2.config import LazyConfig, instantiate
from scipy.spatial import cKDTree

import core.unopose.provider.pfoneref_training_dataset_v2_tar_shape as T

PROJ = Path(__file__).resolve().parents[2]
n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
cfg = LazyConfig.load(str(PROJ / "configs/main_cfg.py"))
dcfg = cfg.dataloader.train.dataset
dcfg._target_ = T.DatasetPoseFreeOneRefv2TarShape
dcfg.num_img_per_epoch = -1
np.random.seed(0)
ds = instantiate(dcfg)
ds.reset()
res = {"GSO": [], "ShapeNetCore": []}
for i in np.random.default_rng(0).choice(len(ds), n, replace=False):
    out = ds.read_data(int(i))
    if out is None:
        continue
    dt = T._LAST["dataset_type"]
    dr = np.median(cKDTree(out["full_ref"].numpy()).query(out["tem1_pts"].numpy())[0])
    dq = np.median(cKDTree(out["full_query"].numpy()).query(out["pts"].numpy())[0])
    res[dt].append((1000 * dr, 1000 * dq, float(out["full_ok"])))
for dt, v in res.items():
    if not v:
        continue
    v = np.array(v)
    print(f"{dt}: n={len(v)} ok={v[:, 2].mean():.2f}  reference median {np.median(v[:, 0]):.1f} mm (>10 mm: {100 * (v[:, 0] > 10).mean():.0f}%)"
          f"  query median {np.median(v[:, 1]):.1f} mm (>10 mm: {100 * (v[:, 1] > 10).mean():.0f}%)")
