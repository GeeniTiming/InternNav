import glob
import gzip
import json
import os
import random
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import habitat_sim
import numpy as np
import quaternion
from PIL import Image

from yawrec.analyze_baseline import load_episodes, motion_steps

CACHE_ROOT = '/mnt/data8t_new/geenitiming/yawrec_rgb_cache'
TIME_BINS = [(12, 25), (25, 45), (45, 75), (75, 505)]


def quat_from_coeff(c):
    return quaternion.quaternion(float(c[3]), float(c[0]), float(c[1]), float(c[2]))


def rot_y(rad):
    return quaternion.from_rotation_vector(np.array([0.0, float(rad), 0.0]))


def find_glb(sc, scene_id_str):
    cands = [
        f'data/scene_data/mp3d_ce/mp3d/{sc}/{sc}.glb',
        os.path.join('data/scene_data/mp3d_ce', scene_id_str),
        scene_id_str,
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    hits = glob.glob(f'data/**/{sc}.glb', recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError(f'找不到 {sc}.glb')


def make_sim(glb_path, gpu_id=0):
    scfg = habitat_sim.SimulatorConfiguration()
    scfg.scene_id = glb_path
    scfg.gpu_device_id = gpu_id
    scfg.enable_physics = False
    if hasattr(scfg, 'load_semantic_mesh'):
        scfg.load_semantic_mesh = False
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = 'rgb'
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.resolution = [480, 640]
    rgb.position = [0.0, 1.25, 0.0]
    rgb.hfov = 79.0
    acfg = habitat_sim.agent.AgentConfiguration()
    acfg.sensor_specifications = [rgb]
    return habitat_sim.Simulator(habitat_sim.Configuration(scfg, [acfg]))


def collect_candidates(log_dir, dgeo_json, src_tag, allowed_scenes=None, mask_pert_margin=4):
    eps = load_episodes(log_dir)
    dgeo_map = json.load(open(dgeo_json))
    samples = []
    pose_lookup = {}  # (src, sc, eid) -> {t: (pos, yaw)}

    for e in eps:
        sc, eid = e['scene_id'], int(e['episode_id'])
        if allowed_scenes is not None and sc not in allowed_scenes:
            continue
        ckey = f'{sc}:{eid}'
        if ckey not in dgeo_map:
            continue
        grec = dgeo_map[ckey]
        t_to_dg = dict(zip(grec['t'], grec['d_geo']))
        ms = motion_steps(e)
        pmap = {int(s['t']): (s['pos'], float(s['yaw'])) for s in ms}
        if not pmap:
            continue
        all_ts = sorted(pmap.keys())
        pose_lookup[(src_tag, sc, eid)] = pmap

        pert_t0 = int(e.get('pert_t0', -1))
        pert_t1 = int(e.get('pert_t1', -1))
        instr = e.get('episode_instruction', '')
        fail = int(e['success'] != 1.0)

        for s in e['steps_log']:
            if not (s.get('s2') and s.get('hist') is not None):
                continue
            t = int(s['t'])
            if t < 12:
                continue
            if pert_t0 >= 0 and pert_t0 <= t <= pert_t1 + mask_pert_margin:
                continue
            dg = float(t_to_dg.get(t, s['d_ref']))
            if not np.isfinite(dg):
                continue
            # 对齐每帧历史索引到真实可查位姿步号
            hist_ts = [h if h in pmap else min(all_ts, key=lambda x: abs(x - h)) for h in s['hist']]
            cur_t = t if t in pmap else min(all_ts, key=lambda x: abs(x - t))
            samples.append({
                'src': src_tag, 'sc': sc, 'eid': eid, 't': t,
                'frame_ts': hist_ts + [cur_t],
                'instr': instr,
                'd_geo': round(dg, 3),
                'fail': fail,
                'y_dev': int(dg > 2.0),
                'y_dev_fail': int(dg > 2.0 and fail == 1),
            })
    return samples, pose_lookup


def sample_matched_t(samples, target_per_class, seed=42):
    """按 TIME_BINS 等时间配对抽样，确保正负样本时间 t 分布完全一致（AUROC(t, y_dev) == 0.50）。"""
    rng = random.Random(seed)
    pos_bins = {i: [] for i in range(len(TIME_BINS))}
    neg_bins = {i: [] for i in range(len(TIME_BINS))}
    for s in samples:
        for bi, (lo, hi) in enumerate(TIME_BINS):
            if lo <= s['t'] < hi:
                (pos_bins if s['y_dev'] == 1 else neg_bins)[bi].append(s)
                break
    # 按每个 bin 中正样本与负样本的共同可用量分配额度
    avail = [min(len(pos_bins[i]), len(neg_bins[i])) for i in range(len(TIME_BINS))]
    tot_avail = sum(avail)
    scale = min(1.0, target_per_class / max(1, tot_avail))
    out = []
    for bi in range(len(TIME_BINS)):
        k = max(1, int(round(avail[bi] * scale))) if avail[bi] > 0 else 0
        k = min(k, avail[bi])
        if k > 0:
            out.extend(rng.sample(pos_bins[bi], k))
            out.extend(rng.sample(neg_bins[bi], k))
    rng.shuffle(out)
    return out


def main():
    t0 = time.time()
    os.makedirs(CACHE_ROOT, exist_ok=True)
    sp = json.load(open('yawrec/train_scene_split.json'))
    tr_scs, se_scs = set(sp['train_scenes']), set(sp['select_scenes'])

    print('[1/3] 收集并做等时间配对抽样 (Train 49 / Select 6 / Val_diag 11)...', flush=True)
    s_nat_tr, p_nat_tr = collect_candidates('./logs/yawrec/s2_train_k40', './logs/yawrec/dgeo_train_k40.json', 'nat', tr_scs)
    s_pert_tr, p_pert_tr = collect_candidates('./logs/yawrec/s2_train_perturb', './logs/yawrec/dgeo_train_perturb.json', 'pert', tr_scs)
    s_sel_all, p_sel = collect_candidates('./logs/yawrec/s2_train_k40', './logs/yawrec/dgeo_train_k40.json', 'nat', se_scs)
    s_val_all, p_val = collect_candidates('./logs/yawrec/s2_baseline', './logs/yawrec/dgeo_val.json', 'val', None)

    pose_all = {**p_nat_tr, **p_pert_tr, **p_sel, **p_val}

    tr_pick = sample_matched_t(s_nat_tr + s_pert_tr, target_per_class=3000, seed=42)
    sel_pick = sample_matched_t(s_sel_all, target_per_class=400, seed=43)
    val_pick = sample_matched_t(s_val_all, target_per_class=1000, seed=44)

    from yawrec.analyze_baseline import auroc
    for nm, pk in [('Train(49) matched-t', tr_pick), ('Select(6) matched-t', sel_pick), ('Val(11)   matched-t', val_pick)]:
        ys = [x['y_dev'] for x in pk]
        ts = [x['t'] for x in pk]
        print(f'  {nm}: n={len(pk):4d} (正={sum(ys)}, 负={len(ys)-sum(ys)}) | AUROC(t, y_dev)={auroc(ys, ts):.4f} (≈0.50即零时间捷径!)')

    # 收集全部需要渲染的唯一帧，按场景分组
    need_by_scene = {}
    for pk in (tr_pick, sel_pick, val_pick):
        for x in pk:
            sc, src, eid = x['sc'], x['src'], x['eid']
            for ft in x['frame_ts']:
                need_by_scene.setdefault(sc, set()).add((src, eid, int(ft)))

    # 读 start_rotation 元信息
    meta_rot = {}
    meta_glb = {}
    for split_name in ('train', 'val_unseen'):
        with gzip.open(f'data/vln_ce/raw_data/r2r/{split_name}/{split_name}.json.gz', 'rt', encoding='utf-8') as f:
            for ep in json.load(f)['episodes']:
                sc = ep['scene_id'].split('/')[-2]
                meta_glb[sc] = ep['scene_id']
                src_keys = ('nat', 'pert') if split_name == 'train' else ('val',)
                for sk in src_keys:
                    meta_rot[(sk, sc, int(ep['episode_id']))] = quat_from_coeff(ep['start_rotation'])

    tot_frames = sum(len(v) for v in need_by_scene.values())
    print(f'\n[2/3] 逐场景渲染并缓存 {tot_frames} 张唯一 384x384 RGB 帧到 {CACHE_ROOT} (共 {len(need_by_scene)} 个场景)...', flush=True)
    rendered = skipped = 0
    for si, sc in enumerate(sorted(need_by_scene.keys()), 1):
        items = sorted(need_by_scene[sc])
        todo = []
        for src, eid, ft in items:
            out_p = os.path.join(CACHE_ROOT, src, f'{sc}_{eid:04d}', f'{ft:04d}.jpg')
            if os.path.isfile(out_p):
                skipped += 1
            else:
                todo.append((src, eid, ft, out_p))
        if not todo:
            continue
        sim = make_sim(find_glb(sc, meta_glb[sc]), gpu_id=0)
        agent = sim.initialize_agent(0)
        for src, eid, ft, out_p in todo:
            os.makedirs(os.path.dirname(out_p), exist_ok=True)
            pos, yaw = pose_all[(src, sc, eid)][ft]
            q0 = meta_rot[(src, sc, eid)]
            st = habitat_sim.AgentState()
            st.position = np.asarray(pos, dtype=np.float32)
            st.rotation = q0 * rot_y(yaw)
            agent.set_state(st, infer_sensor_states=True)
            rgb = sim.get_sensor_observations()['rgb'][:, :, :3]
            Image.fromarray(rgb).resize((384, 384), Image.BILINEAR).save(out_p, quality=85)
            rendered += 1
        sim.close()
        if si % 5 == 0 or si == len(need_by_scene):
            print(f'  [{si:2d}/{len(need_by_scene)}] 新渲染={rendered} | 已跳过={skipped} | 耗时 {time.time()-t0:.1f}s', flush=True)

    manifest_path = os.path.join(CACHE_ROOT, 'lora_manifest_v1.json')
    json.dump({'train': tr_pick, 'select': sel_pick, 'val_diag': val_pick}, open(manifest_path, 'w'))
    print(f'\n[3/3] 全部完成！清单已保存: {manifest_path} (总耗时 {time.time()-t0:.1f}s)', flush=True)


if __name__ == '__main__':
    main()