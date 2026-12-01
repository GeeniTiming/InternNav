import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

from yawrec.analyze_baseline import auroc, first_sustained_dev, load_episodes, motion_steps

L20_KEYS = ('L20_last', 'L20_img', 'L20_txt')


def load_l20_dataset(data_dir, tag=''):
    """一次解压加载某目录下所有正常平视 S2 步的 L20 特征、Δz 及步级/轨迹级标签。"""
    t0 = time.time()
    eps = load_episodes(data_dir)
    feats = {k: [] for k in L20_KEYS}
    dz_map = {k: [] for k in L20_KEYS}
    sc_l, ep_l, t_l, dref_l, fail_l, ent0_l, entm_l = [], [], [], [], [], [], []
    ep_meta = {}

    for ei, e in enumerate(eps):
        sc, eid = e['scene_id'], int(e['episode_id'])
        zp = os.path.join(data_dir, 'zfeat', f'{sc}_{eid:04d}.npz')
        if not os.path.exists(zp):
            continue
        s2m = {int(s['t']): s for s in e['steps_log'] if s.get('s2') and s.get('hist') is not None}
        with np.load(zp) as z:
            zt, zld = z['t'], z['lookdown']
            valid = [i for i in range(len(zt)) if (not bool(zld[i])) and (int(zt[i]) in s2m)]
            if not valid:
                continue
            for k in L20_KEYS:
                arr = z[k][valid].astype(np.float32)
                feats[k].append(arr)
                dz = np.zeros_like(arr)
                if len(arr) > 1:
                    dz[1:] = arr[1:] - arr[:-1]
                dz_map[k].append(dz)

        ms = motion_steps(e)
        t_dev = first_sustained_dev(ms, 2.0, 3)
        ep_meta[(sc, eid)] = {
            'scene': sc,
            'success': int(e['success'] == 1.0),
            'steps': int(e['steps']),
            't_dev': t_dev,
        }
        for i in valid:
            t = int(zt[i])
            s = s2m[t]
            sc_l.append(sc)
            ep_l.append((sc, eid))
            t_l.append(t)
            dref_l.append(float(s['d_ref']))
            fail_l.append(int(e['success'] != 1.0))
            ent0_l.append(float(s.get('ent0', 0.0)))
            entm_l.append(float(s.get('ent_m', 0.0)))
        if (ei + 1) % 600 == 0 or (ei + 1) == len(eps):
            print(f"[{tag}] 加载 {ei+1}/{len(eps)} ({time.time()-t0:.1f}s)", flush=True)

    for k in L20_KEYS:
        feats[k] = np.concatenate(feats[k], axis=0)
        dz_map[k] = np.concatenate(dz_map[k], axis=0)
    dref = np.asarray(dref_l, dtype=np.float32)
    fail = np.asarray(fail_l, dtype=np.float32)
    aux = np.stack([np.asarray(t_l) / 100.0, np.asarray(ent0_l), np.asarray(entm_l)], axis=1).astype(np.float32)
    return {
        'feats': feats,
        'dz': dz_map,
        'aux': aux,
        'scene': np.asarray(sc_l),
        'ep': ep_l,
        't': np.asarray(t_l, dtype=np.int32),
        'dref': dref,
        'fail': fail,
        'y_dev': (dref > 2.0).astype(np.float32),
        'y_dev_fail': ((dref > 2.0) & (fail > 0.5)).astype(np.float32),
        'ep_meta': ep_meta,
    }


def build_X(ds, spec):
    parts = []
    if spec == 'L20_last':
        parts = [ds['feats']['L20_last']]
    elif spec == 'L20_img':
        parts = [ds['feats']['L20_img']]
    elif spec == 'L20_txt':
        parts = [ds['feats']['L20_txt']]
    elif spec == 'L20_all':
        parts = [ds['feats'][k] for k in L20_KEYS]
    elif spec == 'L20_all+dz':
        parts = [ds['feats'][k] for k in L20_KEYS] + [ds['dz']['L20_last'], ds['dz']['L20_txt']]
    elif spec == 'L20_all+dz+aux':
        parts = [ds['feats'][k] for k in L20_KEYS] + [ds['dz']['L20_last'], ds['dz']['L20_txt'], ds['aux']]
    else:
        raise ValueError(spec)
    return np.concatenate(parts, axis=1).astype(np.float32)


class DTrajNet(nn.Module):
    def __init__(self, in_dim, hidden=0, dropout=0.5):
        super().__init__()
        if hidden <= 0:
            self.net = nn.Linear(in_dim, 1)
        else:
            self.net = nn.Sequential(
                nn.Linear(in_dim, hidden),
                nn.LayerNorm(hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, 64),
                nn.GELU(),
                nn.Dropout(0.3),
                nn.Linear(64, 1),
            )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fit_and_eval(X_tr, y_tr, X_sel, y_sel, X_va, y_va, hidden=0, wd=1e-1, lr=3e-4, epochs=18, batch=512, device='cuda'):
    """1:1 均衡采样 BCE 训练（与图 2 阶段一对齐），按 Select 集选最优 epoch。"""
    torch.manual_seed(42)
    np.random.seed(42)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)

    Xtr_t = torch.as_tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    Xsel_t = torch.as_tensor((X_sel - mu) / sd, dtype=torch.float32, device=device)
    Xva_t = torch.as_tensor((X_va - mu) / sd, dtype=torch.float32, device=device)

    pos_idx = np.where(y_tr > 0.5)[0]
    neg_idx = np.where(y_tr <= 0.5)[0]
    steps_per_ep = max(10, int(len(pos_idx) * 2 // batch))

    model = DTrajNet(X_tr.shape[1], hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_sel_auc = -1.0
    best_state = None
    for ep in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            p_i = np.random.choice(pos_idx, size=batch // 2, replace=True)
            n_i = np.random.choice(neg_idx, size=batch // 2, replace=True)
            idx = np.concatenate([p_i, n_i])
            opt.zero_grad()
            logits = model(Xtr_t[idx])
            loss = loss_fn(logits, ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            p_sel = torch.sigmoid(model(Xsel_t)).cpu().numpy()
        sel_auc = auroc(y_sel, p_sel)
        if sel_auc > best_sel_auc:
            best_sel_auc = sel_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_sel = torch.sigmoid(model(Xsel_t)).cpu().numpy()
        p_va = torch.sigmoid(model(Xva_t)).cpu().numpy()
    va_auc = auroc(y_va, p_va)
    return {
        'model': model, 'state': best_state, 'mu': mu, 'sd': sd,
        'sel_auc': best_sel_auc, 'va_auc': va_auc, 'p_sel': p_sel, 'p_va': p_va,
    }


def within_ep_auc(ep_list, y_arr, scores):
    by_ep = {}
    for epk, yi, si in zip(ep_list, y_arr, scores):
        by_ep.setdefault(epk, []).append((yi, si))
    aucs = [auroc([a for a, _ in v], [b for _, b in v]) for v in by_ep.values() if 0 < sum(a for a, _ in v) < len(v)]
    return float(np.mean(aucs)) if aucs else float('nan')


def episode_ema_stats(ds, scores, mask=None, alpha_ema=0.5):
    """计算每条 episode 的 EMA 平滑轨迹，返回 {epk: [(t, m_bar), ...]}。"""
    by_ep = {}
    n = len(scores)
    for i in range(n):
        if mask is not None and not mask[i]:
            continue
        epk = ds['ep'][i]
        t = int(ds['t'][i])
        sc = float(scores[i])
        lst = by_ep.setdefault(epk, [])
        m = sc if not lst else (alpha_ema * sc + (1.0 - alpha_ema) * lst[-1][1])
        lst.append((t, m))
    return by_ep


def eval_threshold(ep_traces, ep_meta, tau):
    """评估某阈值 tau 下的 Episode 级误报率、偏航失败召回率、精确率与提前量。"""
    succ_tot = succ_fp = 0
    devfail_tot = devfail_tp = 0
    all_trig = all_fail_trig = 0
    rem_steps, rem_s2 = [], []
    for epk, trace in ep_traces.items():
        meta = ep_meta[epk]
        # 首次超过 tau 的决策点
        alarm_idx = next((idx for idx, (_, m) in enumerate(trace) if m > tau), None)
        triggered = alarm_idx is not None
        if triggered:
            all_trig += 1
            if meta['success'] == 0:
                all_fail_trig += 1
        if meta['success'] == 1:
            succ_tot += 1
            if triggered:
                succ_fp += 1
        elif meta['t_dev'] is not None:  # 持续偏航且最终失败（主战场 486 条）
            devfail_tot += 1
            if triggered:
                devfail_tp += 1
                t_alarm = trace[alarm_idx][0]
                rem_steps.append(max(0, meta['steps'] - t_alarm))
                rem_s2.append(len(trace) - alarm_idx)
    return {
        'trig_rate': all_trig / max(len(ep_traces), 1),
        'fpr_succ': succ_fp / max(succ_tot, 1),
        'rec_devfail': devfail_tp / max(devfail_tot, 1),
        'prec_fail': all_fail_trig / max(all_trig, 1),
        'med_rem_steps': float(np.median(rem_steps)) if rem_steps else 0.0,
        'med_rem_s2': float(np.median(rem_s2)) if rem_s2 else 0.0,
    }


def main():
    train_dir = sys.argv[1] if len(sys.argv) > 1 else './logs/yawrec/s2_train_k40'
    val_dir = sys.argv[2] if len(sys.argv) > 2 else './logs/yawrec/s2_baseline'
    split_file = sys.argv[3] if len(sys.argv) > 3 else 'yawrec/train_scene_split.json'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    split = json.load(open(split_file))
    tr_scs = set(split['train_scenes'])
    ca_scs = set(split['calib_scenes'])
    se_scs = set(split['select_scenes'])

    print(f"[D_traj] 设备={device} | 正在加载 Train(k40) 与 val_unseen 的 L20 特征...", flush=True)
    ds_tr_all = load_l20_dataset(train_dir, tag='train')
    ds_va = load_l20_dataset(val_dir, tag='val_unseen')

    m_tr = np.array([s in tr_scs for s in ds_tr_all['scene']])
    m_ca = np.array([s in ca_scs for s in ds_tr_all['scene']])
    m_se = np.array([s in se_scs for s in ds_tr_all['scene']])
    print(f"\n=== 样本切分统计 (S2 决策步) ===")
    for nm, m in [('Train (49场景)', m_tr), ('Calib (6场景)', m_ca), ('Select(6场景)', m_se)]:
        print(f"  {nm}: 总步数={m.sum():5d} | d>2m={int(ds_tr_all['y_dev'][m].sum()):4d} ({ds_tr_all['y_dev'][m].mean():.1%}) "
              f"| d>2m&Fail={int(ds_tr_all['y_dev_fail'][m].sum()):4d} ({ds_tr_all['y_dev_fail'][m].mean():.1%})")
    print(f"  val_unseen(11): 总步数={len(ds_va['t']):5d} | d>2m={int(ds_va['y_dev'].sum()):4d} ({ds_va['y_dev'].mean():.1%}) "
          f"| d>2m&Fail={int(ds_va['y_dev_fail'].sum()):4d} ({ds_va['y_dev_fail'].mean():.1%})\n", flush=True)

    # ---------- 1. 特征 & 结构 & 标签迁移对比 ----------
    print("=== 1. Train(49场景) -> Select(6场景) / val_unseen(11未见场景) 真实迁移对比 ===")
    hdr = f"{'配置 (特征 | 模型 | 目标)':38s} | {'Select':>7s} | {'val d>2m':>8s} | {'val d>2&F':>9s} | {'val 轨迹内':>9s}"
    print(hdr)
    print("-" * len(hdr), flush=True)

    configs = [
        ('L20_last',       0,   1e-1, 'y_dev'),
        ('L20_img',        0,   1e-1, 'y_dev'),
        ('L20_txt',        0,   1e-1, 'y_dev'),
        ('L20_all',        0,   2e-1, 'y_dev'),
        ('L20_all+dz',     0,   2e-1, 'y_dev'),
        ('L20_all+dz+aux', 0,   2e-1, 'y_dev'),
        ('L20_all',        256, 1e-2, 'y_dev'),
        ('L20_all+dz',     256, 1e-2, 'y_dev'),
        ('L20_all',        0,   2e-1, 'y_dev_fail'),
        ('L20_all+dz',     256, 1e-2, 'y_dev_fail'),
    ]

    best_pack = None
    best_key_score = -1.0
    for spec, hid, wd, tgt in configs:
        X_all = build_X(ds_tr_all, spec)
        X_va = build_X(ds_va, spec)
        y_all = ds_tr_all[tgt]
        y_va_tgt = ds_va[tgt]
        res = fit_and_eval(
            X_all[m_tr], y_all[m_tr],
            X_all[m_se], y_all[m_se],
            X_va, y_va_tgt,
            hidden=hid, wd=wd, device=device,
        )
        auc_dev = auroc(ds_va['y_dev'], res['p_va'])
        auc_df = auroc(ds_va['y_dev_fail'], res['p_va'])
        auc_in = within_ep_auc(ds_va['ep'], ds_va['y_dev'], res['p_va'])
        tag = f"{spec:14s} | {'MLP' if hid else 'Lin':3s} | {tgt:10s}"
        print(f"{tag:38s} | {res['sel_auc']:7.4f} | {auc_dev:8.4f} | {auc_df:9.4f} | {auc_in:9.4f}", flush=True)

        # 按 Select 集 AUROC 选最优模型（绝不用 val_unseen 挑模型！）
        if res['sel_auc'] > best_key_score:
            best_key_score = res['sel_auc']
            best_pack = (spec, hid, wd, tgt, res, X_all, X_va)

    spec, hid, wd, tgt, best_res, X_all, X_va = best_pack
    print(f"\n>>> 按 Select 集最优选中: spec={spec}, hidden={hid}, target={tgt} (Select AUROC={best_res['sel_auc']:.4f})\n")

    # ---------- 2. 在 Calib(6场景) 上标定共形阈值 & 检查分布偏移 ----------
    model = best_res['model']
    mu, sd = best_res['mu'], best_res['sd']
    with torch.no_grad():
        p_ca = torch.sigmoid(model(torch.as_tensor((X_all[m_ca] - mu) / sd, dtype=torch.float32, device=device))).cpu().numpy()
    p_va = best_res['p_va']

    ca_traces = episode_ema_stats(ds_tr_all, np.zeros(len(ds_tr_all['t'])), mask=None)  # 占位，下面用正确索引
    # 正确为 Calib 构造 EMA 轨迹
    ca_full = np.zeros(len(ds_tr_all['t']), dtype=np.float64)
    ca_full[m_ca] = p_ca
    ca_traces = episode_ema_stats(ds_tr_all, ca_full, mask=m_ca, alpha_ema=0.5)
    va_traces = episode_ema_stats(ds_va, p_va, mask=None, alpha_ema=0.5)

    ca_safe_peaks = np.array([
        max(m for _, m in tr) for epk, tr in ca_traces.items()
        if ds_tr_all['ep_meta'][epk]['success'] == 1 and ds_tr_all['ep_meta'][epk]['t_dev'] is None
    ])
    va_safe_peaks = np.array([
        max(m for _, m in tr) for epk, tr in va_traces.items()
        if ds_va['ep_meta'][epk]['success'] == 1 and ds_va['ep_meta'][epk]['t_dev'] is None
    ])

    print("=== 2. 分数分布偏移体检 (安全成功轨迹的 EMA 峰值) ===")
    print(f"  Calib (6训练场景, n={len(ca_safe_peaks)}): 中位={np.median(ca_safe_peaks):.3f} | "
          f"P80={np.quantile(ca_safe_peaks,0.8):.3f} | P90={np.quantile(ca_safe_peaks,0.9):.3f} | P95={np.quantile(ca_safe_peaks,0.95):.3f}")
    print(f"  val_unseen (11新场景, n={len(va_safe_peaks)}): 中位={np.median(va_safe_peaks):.3f} | "
          f"P80={np.quantile(va_safe_peaks,0.8):.3f} | P90={np.quantile(va_safe_peaks,0.9):.3f} | P95={np.quantile(va_safe_peaks,0.95):.3f}\n")

    print("=== 3. Calib 共形标定阈值 -> val_unseen Episode 级早检诊断 ===")
    print(f"{'Calib α':>8s} | {'τ':>6s} | {'触发率':>7s} | {'成功误报FPR':>11s} | {'偏航失败Recall':>14s} | {'报警Precision':>13s} | {'剩余步/S2':>10s}")
    print("-" * 86)
    n_c = len(ca_safe_peaks)
    taus = {}
    for alpha in (0.30, 0.20, 0.15, 0.10, 0.05):
        q = min(1.0, np.ceil((n_c + 1) * (1.0 - alpha)) / n_c)
        tau = float(np.quantile(ca_safe_peaks, q))
        taus[f'a{int(alpha*100)}'] = tau
        st = eval_threshold(va_traces, ds_va['ep_meta'], tau)
        print(f"{alpha:8.2f} | {tau:6.3f} | {st['trig_rate']:7.1%} | {st['fpr_succ']:11.1%} | "
              f"{st['rec_devfail']:14.1%} | {st['prec_fail']:13.1%} | {st['med_rem_steps']:4.0f} / {st['med_rem_s2']:3.1f}")

    # 额外打印几个直接固定阈值供观察（方便判断是否受 Calib 分布偏移影响）
    print("\n--- 参考扫描（固定 τ 看 val_unseen 权衡曲线）---")
    for tau in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90):
        st = eval_threshold(va_traces, ds_va['ep_meta'], tau)
        print(f"{'fixed':>8s} | {tau:6.3f} | {st['trig_rate']:7.1%} | {st['fpr_succ']:11.1%} | "
              f"{st['rec_devfail']:14.1%} | {st['prec_fail']:13.1%} | {st['med_rem_steps']:4.0f} / {st['med_rem_s2']:3.1f}")

    # 保存最优权重，供下一步直接接入在线闭环
    os.makedirs('./logs/yawrec', exist_ok=True)
    ckpt_path = './logs/yawrec/dtraj_v1.pt'
    torch.save({
        'spec': spec, 'hidden': hid, 'target': tgt, 'alpha_ema': 0.5,
        'in_dim': int(X_all.shape[1]), 'state_dict': best_res['state'],
        'mu': mu.astype(np.float32), 'sd': sd.astype(np.float32),
        'calib_taus': taus,
    }, ckpt_path)
    print(f"\n已保存最优 D_traj 权重到 {ckpt_path}")


if __name__ == '__main__':
    main()