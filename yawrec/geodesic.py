import argparse
import glob
import gzip
import json
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import habitat_sim
import numpy as np

from yawrec.analyze_baseline import load_episodes, motion_steps


def find_navmesh(sc, scene_id_str):
    cands = [
        f'data/scene_data/mp3d_ce/mp3d/{sc}/{sc}.navmesh',
        os.path.join('data/scene_data/mp3d_ce', scene_id_str.replace('.glb', '.navmesh')),
        scene_id_str.replace('.glb', '.navmesh'),
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    hits = glob.glob(f'data/**/{sc}.navmesh', recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError(f'找不到场景 {sc} 的 .navmesh: {cands}')


def build_dense_ref(pf, ref_path, sp, step=0.5):
    snapped_wp = []
    for wp in ref_path:
        w = np.asarray(wp, dtype=np.float32)
        ws = np.asarray(pf.snap_point(w), dtype=np.float32)
        snapped_wp.append(ws if np.isfinite(ws).all() else w)

    pts = []
    for i in range(len(snapped_wp) - 1):
        a, b = snapped_wp[i], snapped_wp[i + 1]
        sp.requested_start = a
        sp.requested_end = b
        if pf.find_path(sp) and len(sp.points) >= 2:
            seg = [np.asarray(p, dtype=np.float32) for p in sp.points]
        else:
            seg = [a, b]
        for j in range(len(seg) - 1):
            p0, p1 = seg[j], seg[j + 1]
            dist = float(np.linalg.norm(p1 - p0))
            n = max(1, int(np.ceil(dist / step)))
            for k in range(n):
                pts.append(p0 + (p1 - p0) * (k / n))
    pts.append(snapped_wp[-1])

    uniq = [pts[0]]
    for p in pts[1:]:
        if float(np.linalg.norm(p - uniq[-1])) >= 0.25:
            uniq.append(p)

    snapped = []
    for p in uniq:
        ps = np.asarray(pf.snap_point(p), dtype=np.float32)
        if np.isfinite(ps).all():
            snapped.append(ps)
    if not snapped:
        return np.asarray(snapped_wp, dtype=np.float32)

    anchor = snapped[0]
    reachable = [anchor]
    for p in snapped[1:]:
        sp.requested_start = anchor
        sp.requested_end = p
        if pf.find_path(sp) and np.isfinite(sp.geodesic_distance):
            reachable.append(p)
    return np.asarray(reachable if len(reachable) >= 2 else snapped, dtype=np.float32)


def geo_to_ref_exact(pf, pos, ref_arr, sp):
    p = np.asarray(pos, dtype=np.float32)
    ps = np.asarray(pf.snap_point(p), dtype=np.float32)
    if np.isfinite(ps).all():
        p = ps
    dists_e = np.linalg.norm(ref_arr - p[None, :], axis=1)
    order = np.argsort(dists_e)
    best = np.inf
    for idx in order:
        if float(dists_e[idx]) >= best + 1e-3:
            break
        sp.requested_start = p
        sp.requested_end = ref_arr[idx]
        if pf.find_path(sp) and np.isfinite(sp.geodesic_distance):
            d = float(sp.geodesic_distance)
            if d < best:
                best = d
    return best


def first_sustained_geo(ts, d_geos, d_th=2.0, n_consec=3):
    run = 0
    for t, g in zip(ts, d_geos):
        if g > d_th:
            run += 1
            if run >= n_consec:
                return int(t)
        else:
            run = 0
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--log_dir', required=True)
    ap.add_argument('--split', choices=['train', 'val_unseen'], required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    t0 = time.time()
    eps = load_episodes(args.log_dir)
    ep_map = {(e['scene_id'], int(e['episode_id'])): e for e in eps}

    json_gz = f'data/vln_ce/raw_data/r2r/{args.split}/{args.split}.json.gz'
    with gzip.open(json_gz, 'rt', encoding='utf-8') as f:
        raw_eps = json.load(f)['episodes']
    meta = {(ep['scene_id'].split('/')[-2], int(ep['episode_id'])): ep for ep in raw_eps}

    by_scene = {}
    for k in ep_map:
        if k in meta:
            by_scene.setdefault(k[0], []).append(k)

    cache = {}
    sp = habitat_sim.ShortestPath()
    done = 0
    for si, sc in enumerate(sorted(by_scene.keys()), 1):
        keys = by_scene[sc]
        nm = find_navmesh(sc, meta[keys[0]]['scene_id'])
        pf = habitat_sim.PathFinder()
        assert pf.load_nav_mesh(nm) and pf.is_loaded, f'NavMesh 加载失败: {nm}'
        for k in keys:
            e = ep_map[k]
            ref_arr = build_dense_ref(pf, meta[k]['reference_path'], sp, step=0.5)
            ms = motion_steps(e)
            ts = [int(s['t']) for s in ms]
            geos = [round(float(geo_to_ref_exact(pf, s['pos'], ref_arr, sp)), 3) for s in ms]
            t_dev = first_sustained_geo(ts, geos, 2.0, 3)
            cache[f'{k[0]}:{k[1]}'] = {'t': ts, 'd_geo': geos, 't_dev_geo': t_dev}
            done += 1
        if si % 10 == 0 or si == len(by_scene):
            print(f'  [{si:2d}/{len(by_scene)}] 累计 {done}/{len(ep_map)} 条 ({time.time()-t0:.1f}s)', flush=True)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(cache, f)

    # 汇总统计（train 自动按 Train 49 / Select 6 / Calib 6 拆分报告）
    def report(label, keys_sub):
        n = len(keys_sub)
        if n == 0:
            return
        n_fail = sum(1 for k in keys_sub if ep_map[k]['success'] != 1)
        tr = [k for k in keys_sub if cache[f'{k[0]}:{k[1]}']['t_dev_geo'] is not None]
        tr_f = sum(1 for k in tr if ep_map[k]['success'] != 1)
        print(f'  {label:14s} | n={n:4d} | SR={(n-n_fail)/n*100:5.1f}% | 测地偏航={len(tr):4d} '
              f'(其中失败={tr_f:4d}, 覆盖失败={tr_f/max(1,n_fail)*100:5.1f}%, 自救={(len(tr)-tr_f)/max(1,len(tr))*100:4.1f}%)')

    print(f'\n=== NavMesh 测地真值汇总 ({args.log_dir} -> {args.out}, {time.time()-t0:.1f}s) ===')
    all_keys = sorted(k for k in ep_map if f'{k[0]}:{k[1]}' in cache)
    report('ALL', all_keys)
    if args.split == 'train' and os.path.isfile('yawrec/train_scene_split.json'):
        sp_cfg = json.load(open('yawrec/train_scene_split.json'))
        for name, sc_key in [('Train (49)', 'train_scenes'), ('Select (6)', 'select_scenes'), ('Calib (6)', 'calib_scenes')]:
            scs = set(sp_cfg[sc_key])
            report(name, [k for k in all_keys if k[0] in scs])


if __name__ == '__main__':
    main()