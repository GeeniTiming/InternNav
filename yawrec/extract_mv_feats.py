import argparse
import gc
import gzip
import json
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import habitat
import numpy as np
import quaternion
import torch
from habitat.utils.geometry_utils import quaternion_from_coeff
from habitat_baselines.config.default import get_config as get_habitat_config
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

import internnav.habitat_extensions.vln.measures  # noqa: F401
from yawrec.analyze_baseline import load_episodes
from yawrec.check_time_norm import get_logits
from yawrec.train_dtraj import episode_ema_stats, load_l20_dataset

ANGLES = (0, 90, 180, -90)  # 0°正前, +90°左, 180°后, -90°右（与单向24步全周扫视完全一致）
CALIB_NORM = (-6.119, 1.148, 1.258)


def rot_y(rad):
    return quaternion.from_rotation_vector(np.array([0.0, float(rad), 0.0]))


def select_poses(split_name, data_dir, dtraj_ckpt, device):
    """用已有 D_traj 计算去水位 EMA z-score，筛出所有灰区/边界 S2 位姿。"""
    ds = load_l20_dataset(data_dir, tag=split_name)
    ck = torch.load(dtraj_ckpt, map_location='cpu', weights_only=False)
    lg = get_logits(ck, ds, device=device)
    a, b, sd = CALIB_NORM
    z_sc = (lg - (a + b * np.log1p(ds['t']))) / sd
    tr = episode_ema_stats(ds, z_sc, alpha_ema=0.6)
    ema_map = {(epk, int(t)): float(m) for epk, seq in tr.items() for t, m in seq}

    # 从原始日志读取每个 (sc, eid, t) 的精确 pos 和 yaw
    eps = load_episodes(data_dir)
    pose_map = {}
    for e in eps:
        sc, eid = e['scene_id'], int(e['episode_id'])
        for s in e['steps_log']:
            if s.get('s2') and s.get('hist') is not None:
                pose_map[(sc, eid, int(s['t']))] = (
                    np.asarray(s['pos'], dtype=np.float32),
                    float(s['yaw']),
                )

    # 读取官方 json.gz 获取每条 episode 的 start_rotation
    raw_gz = f'data/vln_ce/raw_data/r2r/{split_name}/{split_name}.json.gz'
    raw_eps = json.load(gzip.open(raw_gz))['episodes']
    srot_map = {
        (e['scene_id'].split('/')[-2], int(e['episode_id'])): quaternion_from_coeff(e['start_rotation'])
        for e in raw_eps
    }

    selected = []
    for i in range(len(ds['t'])):
        t = int(ds['t'][i])
        if t < 12:
            continue
        epk = ds['ep'][i]
        m_z = ema_map.get((epk, t), -99.0)
        dref = float(ds['dref'][i])
        # train 放宽至 m_z>0.8 或 dref>1.5（确保正负边界都够）；val 覆盖所有 m_z>1.0（含全部 τ_z>=1.5 灰区）
        keep = (m_z > 1.0 or dref > 1.5) if split_name == 'train' else (m_z > 1.3)
        if not keep:
            continue
        key3 = (epk[0], epk[1], t)
        if key3 not in pose_map or epk not in srot_map:
            continue
        pos, yaw = pose_map[key3]
        selected.append({
            'row': i,
            'scene': epk[0],
            'eid': epk[1],
            't': t,
            'pos': pos,
            'yaw': yaw,
            'srot': srot_map[epk],
            'm_z': m_z,
        })
    return selected


@torch.no_grad()
def encode_batch(visual, processor, pil_imgs, device):
    inp = processor.image_processor(images=pil_imgs, return_tensors='pt')
    pv = inp['pixel_values'].to(device=device, dtype=torch.bfloat16)
    thw = inp['image_grid_thw'].to(device=device)
    emb = visual(pv, grid_thw=thw)  # (B * M, 3584)
    B = len(pil_imgs)
    assert emb.shape[0] % B == 0, f"Unexpected visual token count: {emb.shape} for B={B}"
    emb = emb.view(B, -1, emb.shape[-1]).float().mean(dim=1)
    return emb.to(torch.float16).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--split', choices=['val_unseen', 'train'], required=True)
    ap.add_argument('--debug', type=int, default=0, help='>0 时仅跑前 N 个位姿冒烟')
    ap.add_argument('--batch_poses', type=int, default=16, help='每批编码多少个位姿（×4视角=64图）')
    args = ap.parse_args()

    t0 = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    data_dir = './logs/yawrec/s2_train_k40' if args.split == 'train' else './logs/yawrec/s2_baseline'
    yaml_cfg = 'yawrec/configs/vln_r2r_train.yaml' if args.split == 'train' else 'scripts/eval/configs/vln_r2r.yaml'

    print(f"[B1:{args.split}] 1/3 筛选灰区边界位姿...", flush=True)
    selected = select_poses(args.split, data_dir, './logs/yawrec/dtraj_ydf.pt', device)
    if args.debug > 0:
        selected = selected[:args.debug]
    print(f"[B1:{args.split}] 共筛出 {len(selected)} 个位姿（耗时 {time.time()-t0:.1f}s）", flush=True)

    # 按场景分组，确保每个 MP3D 场景只加载一次
    by_scene = {}
    for item in selected:
        by_scene.setdefault(item['scene'], []).append(item)

    print(f"[B1:{args.split}] 2/3 仅加载冻结 Qwen2.5-VL 视觉塔（CPU->释放LLM，显存~1.5GB）...", flush=True)
    model_path = 'checkpoints/InternVLA-N1-System2'
    processor = AutoProcessor.from_pretrained(model_path)
    full_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map='cpu', attn_implementation="flash_attention_2"
    )
    visual = full_model.visual.to(device).eval()
    del full_model
    gc.collect()
    torch.cuda.empty_cache()

    print(f"[B1:{args.split}] 3/3 启动 Habitat，逐场景渲染 {len(by_scene)} 个场景的 4 视角...", flush=True)
    cfg = get_habitat_config(yaml_cfg)
    env = habitat.Env(cfg)
    rep_ep = {}
    for ep in env.episodes:
        sc = ep.scene_id.split('/')[-2]
        if sc not in rep_ep:
            rep_ep[sc] = ep

    out_rows, out_scenes, out_eids, out_ts, out_mz, out_feats = [], [], [], [], [], []
    done_poses = 0
    for si, sc in enumerate(sorted(by_scene.keys())):
        items = by_scene[sc]
        env.current_episode = rep_ep[sc]
        env.reset()

        buf_imgs, buf_meta = [], []
        for it in items:
            q_base = it['srot'] * rot_y(it['yaw'])
            for deg in ANGLES:
                q_v = q_base * rot_y(np.deg2rad(deg))
                rgb = env.sim.get_observations_at(
                    position=it['pos'], rotation=q_v, keep_agent_at_new_pose=False
                )['rgb']
                buf_imgs.append(Image.fromarray(rgb).resize((384, 384)))
            buf_meta.append(it)
            if len(buf_meta) >= args.batch_poses:
                emb = encode_batch(visual, processor, buf_imgs, device).reshape(len(buf_meta), len(ANGLES), -1)
                out_feats.append(emb)
                for m in buf_meta:
                    out_rows.append(m['row']); out_scenes.append(m['scene'])
                    out_eids.append(m['eid']); out_ts.append(m['t']); out_mz.append(m['m_z'])
                done_poses += len(buf_meta)
                buf_imgs, buf_meta = [], []

        if buf_meta:
            emb = encode_batch(visual, processor, buf_imgs, device).reshape(len(buf_meta), len(ANGLES), -1)
            out_feats.append(emb)
            for m in buf_meta:
                out_rows.append(m['row']); out_scenes.append(m['scene'])
                out_eids.append(m['eid']); out_ts.append(m['t']); out_mz.append(m['m_z'])
            done_poses += len(buf_meta)

        print(f"[B1:{args.split}] 场景 {si+1}/{len(by_scene)} | 位姿 {done_poses}/{len(selected)} | "
                  f"耗时 {time.time()-t0:.1f}s", flush=True)

    env.close()
    os.makedirs('./logs/yawrec/mv_feats', exist_ok=True)
    suffix = f'_debug{args.debug}' if args.debug > 0 else ''
    out_path = f'./logs/yawrec/mv_feats/mv_vit_{args.split}{suffix}.npz'
    v_mv = np.concatenate(out_feats, axis=0)  # (N, 4, 3584) fp16
    np.savez(
        out_path,
        row=np.asarray(out_rows, dtype=np.int32),
        scene=np.asarray(out_scenes),
        eid=np.asarray(out_eids, dtype=np.int32),
        t=np.asarray(out_ts, dtype=np.int32),
        m_z=np.asarray(out_mz, dtype=np.float32),
        angles=np.asarray(ANGLES, dtype=np.int32),
        v_mv=v_mv,
    )
    print(f"[B1:{args.split}] 完成！保存到 {out_path} | v_mv.shape={v_mv.shape} | "
          f"NaN={int(np.isnan(v_mv).sum())} | 总耗时 {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()