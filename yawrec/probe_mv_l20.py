import copy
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
from internnav.model.utils.vln_utils import split_and_clean
from yawrec.analyze_baseline import auroc, load_episodes
from yawrec.check_time_norm import get_logits
from yawrec.hooks import find_decoder_layers
from yawrec.probe_zfeat import ridge_cv_fast, scene_folds
from yawrec.train_dtraj import episode_ema_stats, load_l20_dataset

ANGLES = (0, 90, 180, -90)
CALIB_NORM = (-6.119, 1.148, 1.258)
BASE_PROMPT = (
    "You are an autonomous navigation assistant. Your task is to <instruction>. "
    "Where should you go next to stay on track? Please output the next waypoint's "
    "coordinates in the image. Please output STOP when you have successfully completed the task."
)


class _StopAtL20(Exception):
    pass


def rot_y(rad):
    return quaternion.from_rotation_vector(np.array([0.0, float(rad), 0.0]))


def main():
    t0 = time.time()
    device = 'cuda'
    rng = np.random.RandomState(42)

    # 1. 从 val_unseen 灰区 (1.5 < m_z <= 3.0) 按 1:1 均匀抽取 400 个位姿（覆盖全部 11 场景）
    print("[probe_mv_l20] 1/4 抽取 val_unseen 灰区 400 个代表位姿...", flush=True)
    ds = load_l20_dataset('./logs/yawrec/s2_baseline', tag='val')
    ck = torch.load('./logs/yawrec/dtraj_ydf.pt', map_location='cpu', weights_only=False)
    lg = get_logits(ck, ds, device=device)
    a, b, sd = CALIB_NORM
    z_raw = (lg - (a + b * np.log1p(ds['t']))) / sd
    tr = episode_ema_stats(ds, z_raw, alpha_ema=0.6)
    ema_map = {(epk, int(t)): float(m) for epk, seq in tr.items() for t, m in seq}
    mz = np.array([ema_map[(ds['ep'][i], int(ds['t'][i]))] for i in range(len(ds['t']))], dtype=np.float32)

    gz = (ds['t'] >= 12) & (mz > 1.5) & (mz <= 3.0)
    pos_pool = np.where(gz & (ds['y_dev'] > 0.5))[0]
    neg_pool = np.where(gz & (ds['y_dev'] <= 0.5))[0]
    pick = np.concatenate([
        rng.choice(pos_pool, size=min(200, len(pos_pool)), replace=False),
        rng.choice(neg_pool, size=min(200, len(neg_pool)), replace=False),
    ])
    pick.sort()
    print(f"  抽样完成: n={len(pick)} (偏航={int(ds['y_dev'][pick].sum())}, 在轨={int((1-ds['y_dev'][pick]).sum())})", flush=True)

    # 建每条 episode 的步位姿索引与指令
    eps = load_episodes('./logs/yawrec/s2_baseline')
    ep_info = {}
    for e in eps:
        sc, eid = e['scene_id'], int(e['episode_id'])
        pose_by_t = {}
        hist_by_t = {}
        for s in e['steps_log']:
            if s['act'] != 5:
                pose_by_t[int(s['t'])] = (np.asarray(s['pos'], dtype=np.float32), float(s['yaw']))
            if s.get('s2') and s.get('hist') is not None:
                hist_by_t[int(s['t'])] = list(s['hist'])
        ep_info[(sc, eid)] = {
            'inst': e['episode_instruction'],
            'pose_by_t': pose_by_t,
            'hist_by_t': hist_by_t,
        }

    raw_eps = json.load(gzip.open('data/vln_ce/raw_data/r2r/val_unseen/val_unseen.json.gz'))['episodes']
    srot_map = {
        (e['scene_id'].split('/')[-2], int(e['episode_id'])): quaternion_from_coeff(e['start_rotation'])
        for e in raw_eps
    }

    # 按场景分组
    by_scene = {}
    for idx_out, r in enumerate(pick):
        epk = ds['ep'][r]
        by_scene.setdefault(epk[0], []).append((idx_out, r, epk, int(ds['t'][r])))

    # 2. 加载冻结 InternVLA-N1-System2，挂 L20 早停 Hook（跳过 L21..27 与 lm_head）
    print("[probe_mv_l20] 2/4 加载冻结 Qwen2.5-VL (L20 早停 Hook)...", flush=True)
    model_path = 'checkpoints/InternVLA-N1-System2'
    processor = AutoProcessor.from_pretrained(model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2', device_map={'': device}
    ).eval()
    img_tok_id = getattr(model.config, 'image_token_id', processor.tokenizer.convert_tokens_to_ids("<|image_pad|>"))
    layers, _ = find_decoder_layers(model)
    l20_idx = len(layers) - 8  # L20
    tap_buf = {}

    def stop_hook(module, args, output):
        h = output[0] if isinstance(output, (tuple, list)) else output
        h = h[0].float()
        m = tap_buf['mask'].to(h.device)
        tap_buf['last'] = h[-1].cpu().numpy()
        tap_buf['img'] = h[m].mean(0).cpu().numpy() if m.any() else np.zeros(h.shape[-1], dtype=np.float32)
        tap_buf['txt'] = h[~m].mean(0).cpu().numpy() if (~m).any() else np.zeros(h.shape[-1], dtype=np.float32)
        raise _StopAtL20()

    handle = layers[l20_idx].register_forward_hook(stop_hook)

    @torch.no_grad()
    def prefill_l20(instruction, hist_imgs, cur_img):
        txt = BASE_PROMPT.replace('<instruction>.', instruction[:-1])
        if hist_imgs:
            txt += f" These are your historical observations: {('<image>' + chr(10)) * len(hist_imgs)}."
        txt += " ahead of you is <image>."
        imgs = hist_imgs + [cur_img]
        parts = split_and_clean(txt)
        content, ii = [], 0
        for p in parts:
            if p == "<image>":
                content.append({"type": "image", "image": imgs[ii]})
                ii += 1
            else:
                content.append({"type": "text", "text": p})
        chat = processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False, add_generation_prompt=True)
        inp = processor(text=[chat], images=imgs, return_tensors='pt').to(device)
        tap_buf.clear()
        tap_buf['mask'] = (inp.input_ids[0] == img_tok_id)
        try:
            model(**inp, use_cache=False)
        except _StopAtL20:
            pass
        return tap_buf['last'], tap_buf['img'], tap_buf['txt']

    # 3. 逐场景渲染 H_t + 4 视角并提取指令+历史条件化 L20 特征
    print("[probe_mv_l20] 3/4 启动 Habitat 提取 400 位姿的 4 视角指令对齐 L20 特征...", flush=True)
    cfg = get_habitat_config('scripts/eval/configs/vln_r2r.yaml')
    env = habitat.Env(cfg)
    rep_ep = {}
    for ep in env.episodes:
        sc = ep.scene_id.split('/')[-2]
        if sc not in rep_ep:
            rep_ep[sc] = ep

    N = len(pick)
    V_last = np.zeros((N, 4, 3584), dtype=np.float32)
    V_img = np.zeros((N, 4, 3584), dtype=np.float32)
    V_txt = np.zeros((N, 4, 3584), dtype=np.float32)
    # 同时记录原 D_traj 直接打在 4 个视角上的 logit 分数（零训练直接看侧/后视角反应！）
    dtraj_net_in = ck['in_dim']
    done = 0

    for si, sc in enumerate(sorted(by_scene.keys())):
        env.current_episode = rep_ep[sc]
        env.reset()
        for idx_out, r, epk, t in by_scene[sc]:
            info = ep_info[epk]
            srot = srot_map[epk]
            pbt = info['pose_by_t']
            all_ts = sorted(pbt.keys())

            def render_at(t_q, deg=0):
                tk = t_q if t_q in pbt else min(all_ts, key=lambda x: abs(x - t_q))
                pos, yaw = pbt[tk]
                q = srot * rot_y(yaw) * rot_y(np.deg2rad(deg))
                rgb = env.sim.get_observations_at(position=pos, rotation=q, keep_agent_at_new_pose=False)['rgb']
                return Image.fromarray(rgb).resize((384, 384))

            hist_ids = info['hist_by_t'].get(t, [])
            hist_imgs = [render_at(h, 0) for h in hist_ids]
            for vi, deg in enumerate(ANGLES):
                cur_img = render_at(t, deg)
                vl, vi_f, vt = prefill_l20(info['inst'], hist_imgs, cur_img)
                V_last[idx_out, vi] = vl
                V_img[idx_out, vi] = vi_f
                V_txt[idx_out, vi] = vt
            done += 1
        print(f"  场景 {si+1}/{len(by_scene)} | 完成 {done}/{N} | 耗时 {time.time()-t0:.1f}s", flush=True)

    handle.remove()
    env.close()
    del model
    torch.cuda.empty_cache()

    # 4. 严格 11 场景留场景 5 折交叉验证：仅 0° vs 0°±90° vs 4视角！
    print("\n=== 4/4 指令+历史条件化多视角 L20 灰区消融 (11 未见场景 5 折交叉验证, n=400) ===")
    y_dev = ds['y_dev'][pick]
    y_df = ds['y_dev_fail'][pick]
    Y2 = np.stack([y_dev, y_df], axis=1)
    folds = scene_folds(ds['scene'][pick], 5)
    lams = (1e1, 1e2, 1e3, 1e4, 1e5)

    def eval_feat(name, X):
        oofs = ridge_cv_fast(X, Y2, folds, lams=lams, device=device)
        b0 = max(auroc(y_dev, arr[:, 0]) for arr in oofs.values())
        b1 = max(auroc(y_df, arr[:, 1]) for arr in oofs.values())
        print(f"  {name:34s} | 灰区 d>2m AUROC={b0:.4f} | 灰区 d>2&F AUROC={b1:.4f}", flush=True)

    print(f"  {'(0) 被动 D_traj 原得分 m_z':34s} | 灰区 d>2m AUROC={auroc(y_dev, mz[pick]):.4f} | 灰区 d>2&F AUROC={auroc(y_df, mz[pick]):.4f}")
    eval_feat('(1) L20_img 仅 0°',            V_img[:, 0])
    eval_feat('(2) L20_img 0° + ±90°',       np.concatenate([V_img[:, 0], V_img[:, 1], V_img[:, 3]], axis=1))
    eval_feat('(3) L20_img 4视角(含180°)',    V_img.reshape(N, -1))
    eval_feat('(4) L20_all 仅 0°',            np.concatenate([V_last[:, 0], V_img[:, 0], V_txt[:, 0]], axis=1))
    eval_feat('(5) L20_all 0° + ±90°',       np.concatenate([V_last[:, [0,1,3]].reshape(N,-1), V_img[:, [0,1,3]].reshape(N,-1), V_txt[:, [0,1,3]].reshape(N,-1)], axis=1))
    eval_feat('(6) L20_all 4视角(含180°)',    np.concatenate([V_last.reshape(N,-1), V_img.reshape(N,-1), V_txt.reshape(N,-1)], axis=1))
    # 对比 4 视角差分均值与最值（特征更紧凑防过拟合）
    side_mean = V_img[:, [1, 3]].mean(axis=1)
    back_diff = V_img[:, 2] - V_img[:, 0]
    eval_feat('(7) 紧凑融合: 0° + 侧均值 + 后差分', np.concatenate([V_img[:, 0], side_mean - V_img[:, 0], back_diff, V_txt[:, 0], V_txt[:, [1,2,3]].mean(1) - V_txt[:, 0]], axis=1))

    print(f"\n[probe_mv_l20] 全部完成，总耗时 {time.time()-t0:.1f}s")


if __name__ == '__main__':
    main()