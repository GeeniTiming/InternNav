import glob
import gzip
import json
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import habitat_sim
import numpy as np

from yawrec.analyze_baseline import first_sustained_dev, load_episodes, motion_steps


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
    raise FileNotFoundError(f'找不到场景 {sc} 的 .navmesh 文件，已检查: {cands}')


def build_dense_ref(pf, ref_path, sp, step=0.5):
    """沿参考路径在 NavMesh 上连接并按 0.5m 加密，同时剔除不可达孤立点。"""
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

    # 统一贴合到 NavMesh，并剔除与起点不连通的孤立点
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
    arr = np.asarray(reachable if len(reachable) >= 2 else snapped, dtype=np.float32)
    return arr


def geo_to_ref_exact(pf, pos, ref_arr, sp, stats):
    """严格精确分支定界计算 min_{r in ref} d_geo(pos, r)，零 MultiGoalShortestPath。"""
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
        stats['sp_calls'] += 1
        if pf.find_path(sp) and np.isfinite(sp.geodesic_distance):
            d = float(sp.geodesic_distance)
            if d < best:
                best = d
    return best


def first_sustained_from_vals(ts, vals, d_th=2.0, n_consec=3):
    run = 0
    for t, v in zip(ts, vals):
        if v > d_th:
            run += 1
            if run >= n_consec:
                return int(t)
        else:
            run = 0
    return None


def main():
    t0 = time.time()
    print("[1/3] 加载日志与 val_unseen.json.gz...", flush=True)
    base_eps = load_episodes('./logs/yawrec/s2_baseline')
    base_map = {(e['scene_id'], int(e['episode_id'])): e for e in base_eps}

    t20_path = './logs/yawrec/online_dtraj_znorm_t20'
    t20_map = {}
    if os.path.isdir(t20_path):
        for e in load_episodes(t20_path):
            t20_map[(e['scene_id'], int(e['episode_id']))] = e

    data_path = 'data/vln_ce/raw_data/r2r/val_unseen/val_unseen.json.gz'
    with gzip.open(data_path, 'rt', encoding='utf-8') as f:
        raw_eps = json.load(f)['episodes']
    ep_meta = {(ep['scene_id'].split('/')[-2], int(ep['episode_id'])): ep for ep in raw_eps}
    print(f"      baseline={len(base_map)} | t20={len(t20_map)} | json={len(ep_meta)} ({time.time()-t0:.1f}s)", flush=True)

    by_scene = {}
    for k in base_map:
        if k in ep_meta:
            by_scene.setdefault(k[0], []).append(k)

    print(f"[2/3] 纯 CPU 加载 NavMesh 并逐场景精确计算测地距离（共 {len(by_scene)} 个场景）...", flush=True)
    all_euc, all_geo = [], []
    ep_euc_trig, ep_geo_trig, ep_succ = {}, {}, {}
    geo_step_lookup = {}
    sp = habitat_sim.ShortestPath()
    stats = {'sp_calls': 0, 'steps': 0}
    done_eps = 0

    for si, sc in enumerate(sorted(by_scene.keys()), 1):
        keys = by_scene[sc]
        ts_sc = time.time()
        nm_path = find_navmesh(sc, ep_meta[keys[0]]['scene_id'])
        pf = habitat_sim.PathFinder()
        ok = pf.load_nav_mesh(nm_path)
        assert ok and pf.is_loaded, f"NavMesh 加载失败: {nm_path}"

        # 坐标一致性自检：验证参考路径起点是否严丝合缝落在当前 NavMesh 上
        p0 = np.asarray(ep_meta[keys[0]]['reference_path'][0], dtype=np.float32)
        s0 = np.asarray(pf.snap_point(p0), dtype=np.float32)
        snap_err = float(np.linalg.norm(s0 - p0)) if np.isfinite(s0).all() else float('inf')

        for k in keys:
            t_ep = time.time()
            e = base_map[k]
            ep_succ[k] = int(e['success'] == 1)
            ref_arr = build_dense_ref(pf, ep_meta[k]['reference_path'], sp, step=0.5)

            ms = motion_steps(e)
            ts = [int(s['t']) for s in ms]
            eucs = [float(s['d_ref']) for s in ms]
            c_before = stats['sp_calls']
            geos = [geo_to_ref_exact(pf, s['pos'], ref_arr, sp, stats) for s in ms]
            stats['steps'] += len(ms)

            for t, g in zip(ts, geos):
                geo_step_lookup[(k[0], k[1], t)] = g

            all_euc.extend(eucs)
            all_geo.extend(geos)
            ep_euc_trig[k] = first_sustained_dev(ms, 2.0, 3)
            ep_geo_trig[k] = first_sustained_from_vals(ts, geos, 2.0, 3)
            done_eps += 1

            if done_eps == 1:
                print(f"      首条样本实测: {len(ms)}步, 单目标A*={stats['sp_calls']-c_before}次, "
                      f"耗时={(time.time()-t_ep)*1000:.1f}ms, 起点贴合误差={snap_err:.3f}m", flush=True)
            elif done_eps % 200 == 0:
                print(f"      进度 {done_eps:4d}/{len(base_map)} | 步数={stats['steps']} | "
                      f"均A*/步={stats['sp_calls']/max(1,stats['steps']):.2f} | 累计 {time.time()-t0:.1f}s", flush=True)

        print(f"  [场景 {si:2d}/{len(by_scene)}] {sc} ({len(keys):3d}条) 完成 | "
              f"场景耗时 {time.time()-ts_sc:.1f}s | 累计 {done_eps}/{len(base_map)} ({time.time()-t0:.1f}s)", flush=True)

    print(f"\n[3/3] 汇总统计（总耗时 {time.time()-t0:.1f}s，总步数 {stats['steps']}，均 A*/步 = {stats['sp_calls']/max(1,stats['steps']):.2f}）")

    ae = np.asarray(all_euc, dtype=np.float64)
    ag = np.asarray(all_geo, dtype=np.float64)
    valid = np.isfinite(ag)
    ae, ag = ae[valid], ag[valid]
    diff = ag - ae

    print("\n=== 1. 步级对比（全量 1,839 条所有运动步）===")
    print(f"  有效步数: {len(ae)} (无效/不连通={int((~valid).sum())}) | "
          f"中位差(geo-euc): {np.median(diff):.3f} m | P90差: {np.percentile(diff, 90):.3f} m | P95差: {np.percentile(diff, 95):.3f} m")
    e_hi, g_hi = ae > 2.0, ag > 2.0
    print(f"  两者一致(<=2m): {(~e_hi & ~g_hi).mean()*100:.2f}% | 两者一致(>2m): {(e_hi & g_hi).mean()*100:.2f}%")
    print(f"  ★ 隔墙/绕行漏判 (欧氏<=2m 但 测地>2m): {(~e_hi & g_hi).mean()*100:.2f}% ({int((~e_hi & g_hi).sum())} 步)")
    print(f"    反向差异      (欧氏>2m  但 测地<=2m): {(e_hi & ~g_hi).mean()*100:.2f}% ({int((e_hi & ~g_hi).sum())} 步)")

    keys_all = sorted(ep_succ.keys())
    n_fail = sum(1 - ep_succ[k] for k in keys_all)
    for name, tmap in [("欧氏 d_ref>2m, n>=3", ep_euc_trig), ("NavMesh 测地 d_geo>2m, n>=3", ep_geo_trig)]:
        trigs = [k for k in keys_all if tmap[k] is not None]
        tr_fail = sum(1 - ep_succ[k] for k in trigs)
        tr_succ = sum(ep_succ[k] for k in trigs)
        print(f"\n=== 2. 轨迹级对比 [{name}] ===")
        print(f"  触发条数: {len(trigs)}/{len(keys_all)} ({len(trigs)/len(keys_all)*100:.1f}%) | "
              f"覆盖失败: {tr_fail}/{n_fail} ({tr_fail/n_fail*100:.1f}%) | "
              f"自救率: {tr_succ}/{len(trigs)} ({tr_succ/len(trigs)*100:.1f}%)")

    only_geo = [k for k in keys_all if ep_geo_trig[k] is not None and ep_euc_trig[k] is None]
    only_euc = [k for k in keys_all if ep_euc_trig[k] is not None and ep_geo_trig[k] is None]
    both = [k for k in keys_all if ep_euc_trig[k] is not None and ep_geo_trig[k] is not None]
    dt_earlier = [ep_euc_trig[k] - ep_geo_trig[k] for k in both]
    print(f"\n  轨迹级差异: 两者共同={len(both)} | 仅测地抓到(隔墙)={len(only_geo)} (其中失败={sum(1-ep_succ[k] for k in only_geo)}) | 仅欧氏抓到={len(only_euc)}")
    print(f"  共同触发轨迹中，测地比欧氏提早步数: 中位={np.median(dt_earlier):+.1f} 步, 均值={np.mean(dt_earlier):+.1f} 步, 测地更早占比={(np.asarray(dt_earlier)>0).mean()*100:.1f}%")

    if t20_map:
        print("\n=== 3. znorm_t20 真实在线报警点解剖（欧氏 vs 测地）===")
        groups = {'F->S 救活': [], 'S->F 误伤': [], 'F->F 未救': [], 'S->S 保成': []}
        for k, o in t20_map.items():
            if k not in base_map:
                continue
            b = base_map[k]
            iv = [s for s in o['steps_log'] if s.get('interv')]
            if not iv:
                continue
            t_iv = int(iv[0]['t'])
            b_step = [s for s in b['steps_log'] if int(s['t']) == t_iv and s['act'] != 5]
            if not b_step:
                continue
            de = float(b_step[0]['d_ref'])
            dg = geo_step_lookup.get((k[0], k[1], t_iv), np.nan)
            if not np.isfinite(dg):
                continue
            bs, os_ = int(b['success'] == 1), int(o['success'] == 1)
            gname = ('F->S 救活' if (bs == 0 and os_ == 1) else
                     'S->F 误伤' if (bs == 1 and os_ == 0) else
                     'F->F 未救' if (bs == 0 and os_ == 0) else 'S->S 保成')
            groups[gname].append((de, dg))
        for gn, pairs in groups.items():
            if not pairs:
                continue
            de_a = np.array([p[0] for p in pairs])
            dg_a = np.array([p[1] for p in pairs])
            wall = int(((de_a <= 2.0) & (dg_a > 2.0)).sum())
            print(f"  {gn} (n={len(pairs):3d}) | 欧氏<=2m={((de_a<=2).mean()*100):5.1f}% (中位{np.median(de_a):.2f}m) | "
                  f"测地<=2m={((dg_a<=2).mean()*100):5.1f}% (中位{np.median(dg_a):.2f}m) | 隔墙反转为偏航={wall}条")


if __name__ == '__main__':
    main()