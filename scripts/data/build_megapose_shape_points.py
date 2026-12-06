#!/usr/bin/env python3
"""
Complete-shape targets for the completion auxiliary loss (docs/experiments/coarse_matching.md#e-completion_aux): 2048 area-weighted surface
samples of every MegaPose training object, in the object frame of the MegaPose ground-truth poses (metres), read straight from the mesh zips.

Normalisation of the original meshes to the frame MegaPose rendered them in (checked against ground-truth-posed template depth,
scripts/data/check_megapose_shape_points.py):
  ShapeNetCore  models/model_normalized.obj x 0.1
  GSO           meshes/model.obj, centred on its bounding-box centre, scaled so the longest bounding-box side is 0.2 m

Output (float16, row = obj_id of gso_models.json / shapenet_models.json):
  <out>/GSO.npy (1030, 2048, 3), <out>/ShapeNetCore.npy (52472, 2048, 3), <out>/{GSO,ShapeNetCore}_ok.npy (bool: mesh loaded and sampled)
Usage: python scripts/data/build_megapose_shape_points.py [--out output/shape_points] [--workers 8] [--only GSO|ShapeNetCore] [--limit N]
"""
import argparse
import io
import json
import os
import time
import zipfile
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import trimesh

PROJ = Path(__file__).resolve().parents[2]
D = PROJ / "datasets/MegaPose-Training-Data"
N_PTS = 2048


def normalise(dataset_type, V):
    if dataset_type == "ShapeNetCore":
        return V * 0.1
    c = (V.max(0) + V.min(0)) / 2
    return (V - c) * (0.2 / np.ptp(V, 0).max())


def sample(mesh_bytes, dataset_type, seed):
    mesh = trimesh.load(io.BytesIO(mesh_bytes), file_type="obj", process=False, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0 or mesh.area <= 0:
        return None
    mesh.vertices = normalise(dataset_type, np.asarray(mesh.vertices, np.float64))
    P = np.asarray(trimesh.sample.sample_surface(mesh, N_PTS, seed=seed)[0], np.float32)
    return P if np.isfinite(P).all() else None


def job(args):
    """one zip: GSO = one object, ShapeNet = one synset with many objects -> list of (obj_id, points or None)"""
    dataset_type, zip_path, items = args             # items: [(obj_id, member name)]
    out = []
    try:
        z = zipfile.ZipFile(zip_path)
    except Exception:
        return [(o, None) for o, _ in items]
    for oid, name in items:
        try:
            out.append((oid, sample(z.read(name), dataset_type, seed=oid)))
        except Exception:
            out.append((oid, None))
    return out


def tasks(dataset_type, limit):
    if dataset_type == "GSO":
        models = json.load(open(D / "MegaPose-GSO/train_pbr_web/gso_models.json"))
        T = [(dataset_type, str(D / f"MegaPose-GSO/Google_Scanned_Objects/{m['gso_id']}.zip"), [(m["obj_id"], "meshes/model.obj")]) for m in models]
        return (T[:limit] if limit else T), len(models)
    models = json.load(open(D / "MegaPose-ShapeNetCore/train_pbr_web/shapenet_models.json"))
    by_syn = defaultdict(list)
    for m in models:
        by_syn[m["shapenet_synset_id"]].append(m)
    T = []
    for syn, ms in sorted(by_syn.items()):
        zp = D / f"MegaPose-ShapeNetCore/shapenetcorev2/{syn}.zip"
        names = {}
        for n in zipfile.ZipFile(zp).namelist():                 # source ids in shapenet_models.json lost their leading zeros
            if n.endswith("models/model_normalized.obj"):
                names[n.split("/")[1].lstrip("0")] = n
        items = [(m["obj_id"], names.get(m["shapenet_source_id"].lstrip("0"))) for m in ms]
        missing = [o for o, n in items if n is None]
        if missing:
            print(f"{syn}: {len(missing)} objects without a mesh in the zip", flush=True)
        items = [(o, n) for o, n in items if n is not None]
        if limit:
            items = items[:max(1, limit // len(by_syn))]
        for k in range(0, len(items), 200):                      # chunks, so the pool stays balanced
            T.append((dataset_type, str(zp), items[k:k + 200]))
    return T, len(models)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PROJ / "output/shape_points"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for dt in ("GSO", "ShapeNetCore"):
        if a.only and a.only != dt:
            continue
        T, n_obj = tasks(dt, a.limit)
        pts = np.zeros((n_obj, N_PTS, 3), np.float16)
        ok = np.zeros(n_obj, bool)
        t0, done = time.time(), 0
        with Pool(a.workers) as pool:
            for res in pool.imap_unordered(job, T):
                for oid, P in res:
                    if P is not None:
                        pts[oid], ok[oid] = P.astype(np.float16), True
                done += 1
                if done % max(1, len(T) // 20) == 0:
                    print(f"{dt} {done}/{len(T)} zips, {ok.sum()} objects, {time.time() - t0:.0f}s", flush=True)
        sfx = "_lim" if a.limit else ""
        np.save(out / f"{dt}{sfx}.npy", pts)
        np.save(out / f"{dt}{sfx}_ok.npy", ok)
        print(f"{dt}: {ok.sum()}/{n_obj} objects sampled, {time.time() - t0:.0f}s -> {out}/{dt}{sfx}.npy", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()
