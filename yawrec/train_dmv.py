import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from yawrec.analyze_baseline import auroc
from yawrec.check_time_norm import get_logits
from yawrec.train_dtraj import episode_ema_stats, load_l20_dataset

CALIB_NORM = (-6.119, 1.148, 1.258)


class DMvNet(nn.Module):
    """朝向感知多视角核验器：用当前轨迹表征 z_t 作为 Query，对带 (sinθ, cosθ) 编码的多视角特征做跨视角融合。"""

    def __init__(self, z_dim, v_dim=3584, d_model=256, n_views=4, dropout=0.5):
        super().__init__()
        self.n_views = n_views
        self.q_proj = nn.Sequential(
            nn.Linear(z_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        # 每个视角拼接 [v_θ, v_θ - v_0]（正面视角为 0 差分）+ 相对航向角 (sinθ, cosθ)
        self.v_proj = nn.Sequential(
            nn.Linear(v_dim * 2 + 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.attn = nn.MultiheadAttention(d_model, num_heads=4, dropout=0.2, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(d_model * 3, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, z, v_views, ang_sc):
        # z: (B, z_dim), v_views: (B, V, v_dim), ang_sc: (V, 2)
        B, V, _ = v_views.shape
        q = self.q_proj(z).unsqueeze(1)  # (B, 1, D)
        v0 = v_views[:, :1, :].expand_as(v_views)
        ang = ang_sc.unsqueeze(0).expand(B, V, 2)
        vin = torch.cat([v_views, v_views - v0, ang], dim=-1)
        kv = self.v_proj(vin)  # (B, V, D)
        ctx, _ = self.attn(q, kv, kv, need_weights=False)  # (B, 1, D)
        # 同时拼接 query、注意力融合多视角证据、以及侧/后视角最大激活特征
        v_max = kv.max(dim=1).values
        feat = torch.cat([q.squeeze(1), ctx.squeeze(1), v_max], dim=-1)
        return self.head(feat).squeeze(-1)


def pack_mv_aligned(ds, mv_npz_path, dtraj_ck, device):
    """将 mv_vit_*.npz 与 load_l20_dataset 按 row 精准对齐，同时算出对应的去水位 z-score 与 EMA。"""
    lg = get_logits(dtraj_ck, ds, device=device)
    a, b, sd = CALIB_NORM
    z_raw = (lg - (a + b * np.log1p(ds['t']))) / sd
    tr = episode_ema_stats(ds, z_raw, alpha_ema=0.6)
    ema_map = {(epk, int(t)): float(m) for epk, seq in tr.items() for t, m in seq}

    mv = np.load(mv_npz_path)
    rows = mv['row']
    # z_t = [L20_last, L20_img, L20_txt, dz_last, dz_txt, m_z, log(1+t)/5]
    mz_arr = np.array([ema_map[(ds['ep'][r], int(ds['t'][r]))] for r in rows], dtype=np.float32)
    t_arr = ds['t'][rows]
    z_mat = np.concatenate([
        ds['feats']['L20_last'][rows],
        ds['feats']['L20_img'][rows],
        ds['feats']['L20_txt'][rows],
        ds['dz']['L20_last'][rows],
        ds['dz']['L20_txt'][rows],
        mz_arr[:, None],
        (np.log1p(t_arr) / 5.0)[:, None].astype(np.float32),
    ], axis=1).astype(np.float32)

    return {
        'rows': rows,
        'scene': ds['scene'][rows],
        'ep': [ds['ep'][r] for r in rows],
        't': t_arr,
        'm_z': mz_arr,
        'dref': ds['dref'][rows],
        'y_dev': ds['y_dev'][rows],
        'y_dev_fail': ds['y_dev_fail'][rows],
        'z': z_mat,
        'v': mv['v_mv'].astype(np.float32),  # (N, 4, 3584) [0, +90, 180, -90]
        'angles': mv['angles'],
        'all_traces': tr,
    }


def train_one(tr_pack, se_pack, va_pack, view_idx, target='y_dev', use_z=True, epochs=25, batch=256, device='cuda'):
    torch.manual_seed(42)
    np.random.seed(42)

    angles_rad = np.deg2rad(tr_pack['angles'][view_idx].astype(np.float32))
    ang_sc = torch.as_tensor(np.stack([np.sin(angles_rad), np.cos(angles_rad)], axis=1), device=device)

    Ztr = tr_pack['z'] if use_z else tr_pack['z'][:, -2:]  # 纯多视角消融时只留 (m_z, t) 标量占位
    Zse = se_pack['z'] if use_z else se_pack['z'][:, -2:]
    Zva = va_pack['z'] if use_z else va_pack['z'][:, -2:]

    mu_z, sd_z = Ztr.mean(0, keepdims=True), np.maximum(Ztr.std(0, keepdims=True), 1e-5)
    Vtr, Vse, Vva = tr_pack['v'][:, view_idx], se_pack['v'][:, view_idx], va_pack['v'][:, view_idx]
    mu_v = Vtr.mean(axis=(0, 1), keepdims=True)
    sd_v = np.maximum(Vtr.std(axis=(0, 1), keepdims=True), 1e-5)

    Ztr_t = torch.as_tensor((Ztr - mu_z) / sd_z, device=device)
    Zse_t = torch.as_tensor((Zse - mu_z) / sd_z, device=device)
    Zva_t = torch.as_tensor((Zva - mu_z) / sd_z, device=device)
    Vtr_t = torch.as_tensor((Vtr - mu_v) / sd_v, device=device)
    Vse_t = torch.as_tensor((Vse - mu_v) / sd_v, device=device)
    Vva_t = torch.as_tensor((Vva - mu_v) / sd_v, device=device)

    y_tr = tr_pack[target]
    y_se = se_pack[target]
    ytr_t = torch.as_tensor(y_tr, dtype=torch.float32, device=device)

    pos_i = np.where(y_tr > 0.5)[0]
    neg_i = np.where(y_tr <= 0.5)[0]

    model = DMvNet(Ztr.shape[1], v_dim=Vtr.shape[-1], d_model=256, n_views=len(view_idx)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_sel, best_st = -1.0, None
    steps_ep = max(12, len(pos_i) * 2 // batch)
    for _ in range(epochs):
        model.train()
        for _ in range(steps_ep):
            idx = np.concatenate([
                np.random.choice(pos_i, size=batch // 2, replace=True),
                np.random.choice(neg_i, size=batch // 2, replace=True),
            ])
            opt.zero_grad()
            loss = loss_fn(model(Ztr_t[idx], Vtr_t[idx], ang_sc), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            p_se = torch.sigmoid(model(Zse_t, Vse_t, ang_sc)).cpu().numpy()
        sc = auroc(y_se, p_se)
        if sc > best_sel:
            best_sel = sc
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    model.eval()
    with torch.no_grad():
        outs = []
        for i in range(0, len(Zva_t), 512):
            outs.append(torch.sigmoid(model(Zva_t[i:i+512], Vva_t[i:i+512], ang_sc)).cpu().numpy())
        p_va = np.concatenate(outs)
    return {
        'sel_auc': best_sel, 'p_va': p_va, 'state': best_st,
        'mu_z': mu_z, 'sd_z': sd_z, 'mu_v': mu_v, 'sd_v': sd_v,
        'z_dim': Ztr.shape[1], 'n_views': len(view_idx),
    }


def eval_two_stage_episodes(ds_va, va_pack, p_mv_va, tau_low=1.5, tau_high=3.0, tau_mv=0.65, scan_cooldown=2):
    """在全部 1839 条 val_unseen 上仿真完整两阶段主被动早检（支持证据不足冷却防连续扫视）。"""
    mv_map = {(va_pack['ep'][i], int(va_pack['t'][i])): float(p_mv_va[i]) for i in range(len(p_mv_va))}
    dref_map = {(ds_va['ep'][i], int(ds_va['t'][i])): float(ds_va['dref'][i]) for i in range(len(ds_va['t']))}

    succ_tot = succ_fp = succ_fp_onr = 0
    df_tot = df_tp = 0
    all_trig = all_fail_trig = 0
    total_scans = 0
    lags, alarm_ts = [], []

    for epk, seq in va_pack['all_traces'].items():
        meta = ds_va['ep_meta'][epk]
        alarm_t = None
        last_scan_idx = -99
        for idx, (t, m_z) in enumerate(seq):
            if t < 12:
                continue
            if m_z > tau_high:
                alarm_t = t
                break
            elif m_z > tau_low and (idx - last_scan_idx) >= scan_cooldown:
                p_mv = mv_map.get((epk, t))
                if p_mv is not None:
                    total_scans += 1
                    last_scan_idx = idx
                    if p_mv > tau_mv:
                        alarm_t = t
                        break
        if alarm_t is not None:
            all_trig += 1
            if meta['success'] == 0:
                all_fail_trig += 1
        if meta['success'] == 1:
            succ_tot += 1
            if alarm_t is not None:
                succ_fp += 1
                if dref_map.get((epk, alarm_t), 9.0) <= 2.0:
                    succ_fp_onr += 1
        elif meta['t_dev'] is not None:
            df_tot += 1
            if alarm_t is not None:
                df_tp += 1
                lags.append(alarm_t - meta['t_dev'])
                alarm_ts.append(alarm_t)

    fpr = succ_fp / max(succ_tot, 1)
    tpr = df_tp / max(df_tot, 1)
    return {
        'trig': all_trig,
        'fpr': fpr, 'tpr': tpr, 'ratio': tpr / max(fpr, 1e-6),
        'prec': all_fail_trig / max(all_trig, 1),
        'fp_onr': succ_fp_onr / max(succ_fp, 1),
        'med_t': float(np.median(alarm_ts)) if alarm_ts else 0.0,
        'med_lag': float(np.median(lags)) if lags else 0.0,
        'scans_per_ep': total_scans / max(len(va_pack['all_traces']), 1),
    }


def slice_pack(pack, mask):
    out = {}
    for k, v in pack.items():
        if k in ('angles', 'all_traces'):
            out[k] = v
        elif isinstance(v, list):
            out[k] = [v[i] for i in range(len(v)) if mask[i]]
        else:
            out[k] = v[mask]
    return out


def main():
    t0 = time.time()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    split = json.load(open('yawrec/train_scene_split.json'))
    tr_scs, se_scs = set(split['train_scenes']), set(split['select_scenes'])

    ck = torch.load('./logs/yawrec/dtraj_ydf.pt', map_location='cpu', weights_only=False)
    ds_tr = load_l20_dataset('./logs/yawrec/s2_train_k40', tag='train')
    ds_va = load_l20_dataset('./logs/yawrec/s2_baseline', tag='val_unseen')

    p_tr_all = pack_mv_aligned(ds_tr, './logs/yawrec/mv_feats/mv_vit_train.npz', ck, device)
    p_va = pack_mv_aligned(ds_va, './logs/yawrec/mv_feats/mv_vit_val_unseen.npz', ck, device)

    m_tr = np.array([s in tr_scs for s in p_tr_all['scene']])
    m_se = np.array([s in se_scs for s in p_tr_all['scene']])
    p_tr = slice_pack(p_tr_all, m_tr)
    p_se = slice_pack(p_tr_all, m_se)

    # 重点关注真正的灰区子集: 1.5 < m_z <= 3.0
    gz_va = (p_va['m_z'] > 1.5) & (p_va['m_z'] <= 3.0)
    print(f"\n=== 灰区多视角样本统计 ===")
    print(f"  Train (49场景): n={len(p_tr['t'])} | d>2m={p_tr['y_dev'].mean():.1%} | d>2&F={p_tr['y_dev_fail'].mean():.1%}")
    print(f"  Select(6场景) : n={len(p_se['t'])} | d>2m={p_se['y_dev'].mean():.1%} | d>2&F={p_se['y_dev_fail'].mean():.1%}")
    print(f"  val 全部(m>1.3): n={len(p_va['t'])} | d>2m={p_va['y_dev'].mean():.1%} | d>2&F={p_va['y_dev_fail'].mean():.1%}")
    print(f"  val 灰区(1.5-3): n={int(gz_va.sum())} | d>2m={p_va['y_dev'][gz_va].mean():.1%} | d>2&F={p_va['y_dev_fail'][gz_va].mean():.1%}\n")

    print("=== 1. 视角消融对比（验证 补看 ±90° / 180° 的真实增益）===")
    hdr = f"{'方案 (特征 | 视角 | 目标)':38s} | {'Select':>7s} | {'val灰区 d>2':>11s} | {'val灰区 d>2&F':>13s} | {'val全部 d>2':>11s}"
    print(hdr)
    print("-" * len(hdr), flush=True)

    # 基线 (0): 仅被动 D_traj 的 m_z
    print(f"{'(0) 被动 D_traj (仅 m_z)':38s} | {'  —  ':>7s} | "
          f"{auroc(p_va['y_dev'][gz_va], p_va['m_z'][gz_va]):11.4f} | "
          f"{auroc(p_va['y_dev_fail'][gz_va], p_va['m_z'][gz_va]):13.4f} | "
          f"{auroc(p_va['y_dev'], p_va['m_z']):11.4f}", flush=True)

    exps = [
        ('(1) 纯ViT (仅0°,无z_t) | y_dev',      [0],          'y_dev',      False),
        ('(2) 纯ViT (4视角,无z_t)| y_dev',      [0, 1, 2, 3], 'y_dev',      False),
        ('(3) D_mv (z_t + 仅0°)  | y_dev',      [0],          'y_dev',      True),
        ('(4) D_mv (z_t + 0,±90) | y_dev',      [0, 1, 3],    'y_dev',      True),
        ('(5) D_mv (z_t + 4视角) | y_dev',      [0, 1, 2, 3], 'y_dev',      True),
        ('(6) D_mv (z_t + 仅0°)  | y_dev_fail', [0],          'y_dev_fail', True),
        ('(7) D_mv (z_t + 0,±90) | y_dev_fail', [0, 1, 3],    'y_dev_fail', True),
        ('(8) D_mv (z_t + 4视角) | y_dev_fail', [0, 1, 2, 3], 'y_dev_fail', True),
    ]
    saved = {}
    for name, vidx, tgt, uz in exps:
        r = train_one(p_tr, p_se, p_va, vidx, target=tgt, use_z=uz, device=device)
        a_gz = auroc(p_va['y_dev'][gz_va], r['p_va'][gz_va])
        a_gzf = auroc(p_va['y_dev_fail'][gz_va], r['p_va'][gz_va])
        a_all = auroc(p_va['y_dev'], r['p_va'])
        print(f"{name:38s} | {r['sel_auc']:7.4f} | {a_gz:11.4f} | {a_gzf:13.4f} | {a_all:11.4f}", flush=True)
        saved[name] = (r, vidx, tgt)

    # 选 (5) 或 (8) 里 Select 更好的（或分别打两阶段闭环表）
    print("\n=== 2. 全量 1839 条两阶段主被动协同早检仿真 (τ_low=1.5, τ_high=3.0, 冷却2次S2) ===")
    print(f"{'方案 / τ_mv':24s} | {'触发数':>5s} | {'FPR(成)':>7s} | {'TPR(偏败)':>9s} | {'TPR/FPR':>7s} | {'Prec':>6s} | {'误报在轨%':>9s} | {'滞后步':>6s} | {'扫视/条':>7s}")
    print("-" * 102)
    # 先打印纯被动 D_traj (τ=3.0 和 τ=2.5) 作为对照
    for tz in (3.0, 2.5):
        r0 = eval_two_stage_episodes(ds_va, p_va, np.zeros(len(p_va['t'])), tau_low=99.0, tau_high=tz, tau_mv=99.0)
        print(f"{f'仅被动 D_traj (τ={tz})':24s} | {r0['trig']:5d} | {r0['fpr']:7.1%} | {r0['tpr']:9.1%} | "
              f"{r0['ratio']:7.2f} | {r0['prec']:6.1%} | {r0['fp_onr']:9.1%} | {r0['med_lag']:+5.1f} | {r0['scans_per_ep']:7.2f}")

    best_r, best_vidx, best_tgt = saved['(8) D_mv (z_t + 4视角) | y_dev_fail']
    for tmv in (0.50, 0.65, 0.75, 0.85, 0.90, 0.95):
        r2 = eval_two_stage_episodes(ds_va, p_va, best_r['p_va'], tau_low=1.5, tau_high=3.0, tau_mv=tmv)
        print(f"{f'D_traj+D_mv(4视角) {tmv:.2f}':24s} | {r2['trig']:5d} | {r2['fpr']:7.1%} | {r2['tpr']:9.1%} | "
              f"{r2['ratio']:7.2f} | {r2['prec']:6.1%} | {r2['fp_onr']:9.1%} | {r2['med_lag']:+5.1f} | {r2['scans_per_ep']:7.2f}")

    torch.save({
        'view_idx': best_vidx, 'target': best_tgt, 'angles': p_tr['angles'][best_vidx],
        'z_dim': best_r['z_dim'], 'state_dict': best_r['state'],
        'mu_z': best_r['mu_z'], 'sd_z': best_r['sd_z'], 'mu_v': best_r['mu_v'], 'sd_v': best_r['sd_v'],
    }, './logs/yawrec/dmv_vit_v1.pt')
    print(f"\n已保存 D_mv 权重到 ./logs/yawrec/dmv_vit_v1.pt（总耗时 {time.time()-t0:.1f}s）")


if __name__ == '__main__':
    main()