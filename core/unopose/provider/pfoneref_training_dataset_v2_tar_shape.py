"""
MegaPose training samples (tar shards, pfoneref_training_dataset_v2_tar.py) plus the object's complete shape for the completion auxiliary
loss (core/unopose/model/completion_aux.py, docs/experiments/coarse_matching.md#e-completion_aux).

The original sample is unchanged, and so is the global random stream (the target subsample uses its own generator seeded by the index),
so the run sees the same samples as the plain tar loader.  Added keys:
  full_ref    (N_FULL,3) mesh surface points in the frame of tem1_pts (reference camera, then the training-time random rotation), metres
  full_query  (N_FULL,3) the same points in the frame of pts (query camera, through the ground-truth relative pose incl. the translation jitter)
  full_ok     () 1 if the object has a mesh in output/shape_points (scripts/data/build_megapose_shape_points.py), else 0 (loss masked)
"""
import os.path as osp

import numpy as np
import torch

import core.unopose.provider.pfoneref_training_dataset_v2 as base
from core.unopose.provider.pfoneref_training_dataset_v2_tar import DatasetPoseFreeOneRefv2Tar

N_FULL = 1024
_LAST = {}
_orig_rand_rot = base.get_random_rotation


def _rec_rand_rot():
    R = _orig_rand_rot()
    _LAST["rand_R"] = np.asarray(R, np.float32)
    return R


base.get_random_rotation = _rec_rand_rot   # read_data looks the name up in the module at call time


class DatasetPoseFreeOneRefv2TarShape(DatasetPoseFreeOneRefv2Tar):
    def __init__(self, cfg, num_img_per_epoch=-1, tar_index_dir=None, shape_dir=None):
        self.shape_dir = shape_dir or osp.join(osp.dirname(osp.abspath(__file__)), "../../../output/shape_points")
        self._shapes = None
        super().__init__(cfg, num_img_per_epoch=num_img_per_epoch, tar_index_dir=tar_index_dir)
        for dt in ("GSO", "ShapeNetCore"):
            if not osp.exists(osp.join(self.shape_dir, f"{dt}.npy")):
                raise FileNotFoundError(f"{self.shape_dir}/{dt}.npy missing (scripts/data/build_megapose_shape_points.py)")

    def __getstate__(self):
        state = super().__getstate__()
        state["_shapes"] = None
        return state

    def shapes(self):
        if self._shapes is None:   # memory-mapped per process: the ~0.7 GB tables are shared through the page cache, not copied per worker
            self._shapes = {dt: (np.load(osp.join(self.shape_dir, f"{dt}.npy"), mmap_mode="r"), np.load(osp.join(self.shape_dir, f"{dt}_ok.npy")))
                            for dt in ("GSO", "ShapeNetCore")}
        return self._shapes

    def _get_template(self, dataset_type, obj_id):
        out = super()._get_template(dataset_type, obj_id)
        _LAST.update(dataset_type=dataset_type, obj_id=obj_id, tem_pose=out[3])
        return out

    def read_data(self, index):
        _LAST.clear()
        out = super().read_data(index)
        if out is None:
            return None
        dt, oid, T1, Rr = _LAST["dataset_type"], int(_LAST["obj_id"]), _LAST["tem_pose"], _LAST["rand_R"]
        pts, ok = self.shapes()[dt]
        M = np.asarray(pts[oid], np.float32)
        M = M[np.random.default_rng(index).choice(len(M), N_FULL, replace=False)]
        Pr = (M @ T1[:3, :3].T + T1[:3, 3]) @ Rr                              # object -> reference camera -> random rotation (as tem1_pts)
        R, t = out["rotation_label"].numpy(), out["translation_label"].numpy()
        Pq = Pr @ R.T + t                                                    # -> query camera (as pts)
        out["full_ref"] = torch.from_numpy(Pr.astype(np.float32))
        out["full_query"] = torch.from_numpy(Pq.astype(np.float32))
        out["full_ok"] = torch.tensor(float(ok[oid]))
        return out
