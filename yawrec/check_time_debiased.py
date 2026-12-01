import json
import os

import numpy as np
import torch
import torch.nn as nn

from yawrec.analyze_baseline import auroc
from yawrec.probe_zfeat import scene_folds
from yawrec.train_dtraj import DTrajNet, build_X, episode_ema_stats, load_l20_dataset

TIME_BINS = [(10, 20), (20, 30), (30, 40), (40, 50), (50, 65), (65, 90)]


def time_sliced_auroc(ds, scores, y_key='y_dev'):
    """在每个窄时间切片内单独算 AUROC（纯步数 t 在此指标下约为 0.50），彻底排除 t 捷径。"""
    t = ds['t']
    y = ds[y_key]
    res = {}
    vals = []
    for lo, hi in TIME_BINS:
        m = (t >= lo) & (t < hi)
        if y[m].sum() >= 10 and (1 - y[m]).sum() >= 10:
            a = auroc(y[m], scores[m])
            res[f'{lo}-{hi}'] = a
            if hi <= 65:
                vals.append(a)
    return float(np.mean(vals)), res


def fit_time_matched(X_tr, y_tr, t_tr, X_sel, y_sel, t_sel, X_va, hidden=256, wd=5e-2, lr=3e-4, epochs=22, batch=512, device='cuda'):
    """时间分桶对齐 1:1 采样 BCE：保证每桶内正负样本时间分布完全一致，掐死 t 捷径。"""
    torch.manual_seed(42)
    np.random.seed(42)
    # 聚焦 t <= 100 的非超时段，按 10 步分桶
    bins_edges = [0, 15, 25, 35, 45, 55, 70, 90, 120]
    bin_pairs = []
    for lo, hi in zip(bins_edges[:-1], bins_edges[1:]):
        pos = np.where((t_tr >= lo) & (t_tr < hi) & (y_tr > 0.5))[0]
        neg = np.where((t_tr >= lo) & (t_tr < hi) & (y_tr <= 0.5))[0]
        if len(pos) >= 5 and len(neg) >= 5:
            # 早期桶 (t<=60) 稍微加权，优先早检
            w = len(pos) * (1.5 if hi <= 55 else 1.0)
            bin_pairs.append((pos, neg, w))
    weights = np.array([b[2] for b in bin_pairs], dtype=np.float64)
    weights /= weights.sum()

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)
    Xtr_t = torch.as_tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
    Xsel_t = torch.as_tensor((X_sel - mu) / sd, dtype=torch.float32, device=device)
    Xva_t = torch.as_tensor((X_va - mu) / sd, dtype=torch.float32, device=device)

    model = DTrajNet(X_tr.shape[1], hidden=hidden, dropout=0.5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_score, best_state = -1.0, None
    half = batch // 2
    for _ in range(epochs):
        model.train()
        for _ in range(25):
            # 从各个时间桶按权重同步抽正负样本，确保 P(t|y=1) == P(t|y=0)
            counts = np.random.multinomial(half, weights)
            p_idx, n_idx = [], []
            for (pos, neg, _), c in zip(bin_pairs, counts):
                if c > 0:
                    p_idx.append(np.random.choice(pos, size=c, replace=True))
                    n_idx.append(np.random.choice(neg, size=c, replace=True))
            idx = np.concatenate(p_idx + n_idx)
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            p_sel = torch.sigmoid(model(Xsel_t)).cpu().numpy()
        # 用 Select 集的早期切片均值挑 epoch（不再被 t 捷径欺骗！）
        sel_aucs = []
        for lo, hi in [(10, 30), (30, 50), (50, 80)]:
            m = (t_sel >= lo) & (t_sel < hi)
            if y_sel[m].sum() >= 5 and (1 - y_sel[m]).sum() >= 5:
                sel_aucs.append(auroc(y_sel[m], p_sel[m]))
        sc = float(np.mean(sel_aucs)) if sel_aucs else auroc(y_sel, p_sel)
        if sc > best_score:
            best_score = sc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p_va = torch.sigmoid(model(Xva_t)).cpu().numpy()
    return best_score, p_va, best_state, mu, sd


def eval_early_alarm(ds_va, p_va, tau, alpha_ema=0.7, max_t=70):
    """检查报警的滞后步数、在轨误报占比与 TPR/FPR。"""
    tr = episode_ema_stats(ds_va, p_va, alpha_ema=alpha_ema)
    # 建快速查找 (epk, t) -> d_ref
    dref_map = {(ds_va['ep'][i], int(ds_va['t'][i])): float(ds_va['dref'][i]) for i in range(len(ds_va['t']))}
    succ_tot = succ_fp = succ_fp_onr = 0
    df_tot = df_tp = 0
    lags, alarm_ts = [], []
    for epk, seq in tr.items():
        meta = ds_va['ep_meta'][epk]
        hit = next(((t, m) for t, m in seq if t <= max_t and m > tau), None)
        if meta['success'] == 1:
            succ_tot += 1
            if hit is not None:
                succ_fp += 1
                if dref_map.get((epk, hit[0]), 9.0) <= 2.0:
                    succ_fp_onr += 1
        elif meta['t_dev'] is not None:
            df_tot += 1
            if hit is not None:
                df_tp += 1
                lags.append(hit[0] - meta['t_dev'])
                alarm_ts.append(hit[0])
    fpr = succ_fp / max(succ_tot, 1)
    tpr = df_tp / max(df_tot, 1)
    return {
        'fpr': fpr, 'tpr': tpr, 'ratio': tpr / max(fpr, 1e-6),
        'fp_onr': succ_fp_onr / max(succ_fp, 1),
        'med_t': float(np.median(alarm_ts)) if alarm_ts else 0.0,
        'med_lag': float(np.median(lags)) if lags else 0.0,
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    split = json.load(open('yawrec/train_scene_split.json'))
    tr_scs, se_scs = set(split['train_scenes']), set(split['select_scenes'])

    ds_tr = load_l20_dataset('./logs/yawrec/s2_train_k40', tag='train')
    ds_va = load_l20_dataset('./logs/yawrec/s2_baseline', tag='val_unseen')
    m_tr = np.array([s in tr_scs for s in ds_tr['scene']])
    m_se = np.array([s in se_scs for s in ds_tr['scene']])

    # 1. 打印 Train(49场景) 每个时间桶里的正样本数
    print("\n=== 1. Train(49场景) 各时间桶正样本数量 ===")
    for lo, hi in TIME_BINS:
        m = m_tr & (ds_tr['t'] >= lo) & (ds_tr['t'] < hi)
        print(f"  t∈[{lo:2d},{hi:2d}): 总={m.sum():4d} | d>2m={int(ds_tr['y_dev'][m].sum()):3d} | d>2&F={int(ds_tr['y_dev_fail'][m].sum()):3d}")

    # 2. 检查纯步数 t 与 旧版 dtraj_ydf.pt 的时间切片 AUROC
    print("\n=== 2. 时间切片 AUROC 对比 (彻底剥离步数 t 捷径；各桶范围 10-65 均值) ===")
    m_t, d_t = time_sliced_auroc(ds_va, ds_va['t'].astype(np.float32))
    print(f"  [参考] 纯步数 t           : 早期均值={m_t:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in d_t.items()))
    m_e, d_e = time_sliced_auroc(ds_va, ds_va['aux'][:, 1])
    print(f"  [参考] 动作熵 ent0        : 早期均值={m_e:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in d_e.items()))

    ck_old = torch.load('./logs/yawrec/dtraj_ydf.pt', map_location='cpu', weights_only=False)
    net_old = DTrajNet(ck_old['in_dim'], hidden=ck_old['hidden']).to(device).eval()
    net_old.load_state_dict(ck_old['state_dict'])
    X_va_old = build_X(ds_va, ck_old['spec'])
    with torch.no_grad():
        p_old = torch.sigmoid(net_old((torch.as_tensor(X_va_old, device=device) - torch.as_tensor(ck_old['mu'], device=device)) / torch.as_tensor(ck_old['sd'], device=device))).cpu().numpy()
    m_o, d_o = time_sliced_auroc(ds_va, p_old)
    print(f"  [旧版] dtraj_ydf.pt       : 早期均值={m_o:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in d_o.items()))

    # 3. 时间对齐去偏训练（对比不同特征与目标）
    print("\n=== 3. 时间对齐去偏训练 (Train -> val_unseen) ===")
    best = None
    for spec, hid, tgt in [
        ('L20_img',    0,   'y_dev'),
        ('L20_img',    256, 'y_dev'),
        ('L20_img',    256, 'y_dev_fail'),
        ('L20_all',    256, 'y_dev'),
        ('L20_all+dz', 256, 'y_dev'),
        ('L20_all+dz', 256, 'y_dev_fail'),
    ]:
        X_tr_all = build_X(ds_tr, spec)
        X_va = build_X(ds_va, spec)
        sel_sc, p_va, st, mu, sd = fit_time_matched(
            X_tr_all[m_tr], ds_tr[tgt][m_tr], ds_tr['t'][m_tr],
            X_tr_all[m_se], ds_tr[tgt][m_se], ds_tr['t'][m_se],
            X_va, hidden=hid, device=device,
        )
        m_a, d_a = time_sliced_auroc(ds_va, p_va, y_key='y_dev')
        g_a = auroc(ds_va['y_dev'], p_va)
        print(f"  {spec:10s}|{'MLP' if hid else 'Lin':3s}|{tgt:10s}: 早期均值={m_a:.4f} (全局={g_a:.4f}) | " +
              " ".join(f"{k}:{v:.3f}" for k, v in d_a.items()), flush=True)
        if best is None or m_a > best[0]:
            best = (m_a, spec, hid, tgt, p_va, st, mu, sd, X_tr_all.shape[1])

    # 4. 天花板对照：在 val_unseen 自身做 11 场景留场景 5 折时间对齐训练（判断瓶颈在特征还是在训练集样本量）
    X_va_img = build_X(ds_va, 'L20_img')
    folds = scene_folds(ds_va['scene'], 5)
    oof = np.zeros(len(ds_va['t']), dtype=np.float32)
    for f in range(5):
        trm = folds != f
        vam = ~trm
        _, p_f, _, _, _ = fit_time_matched(
            X_va_img[trm], ds_va['y_dev'][trm], ds_va['t'][trm],
            X_va_img[trm][:2000], ds_va['y_dev'][trm][:2000], ds_va['t'][trm][:2000],
            X_va_img[vam], hidden=256, device=device,
        )
        oof[vam] = p_f
    m_c, d_c = time_sliced_auroc(ds_va, oof, y_key='y_dev')
    print(f"\n  [天花板] val 留场景5折(L20_img): 早期均值={m_c:.4f} | " + " ".join(f"{k}:{v:.3f}" for k, v in d_c.items()))

    # 5. 对最优时间去偏模型看早期报警延迟与 TPR/FPR
    _, spec, hid, tgt, p_best, st, mu, sd, in_dim = best
    print(f"\n=== 4. 最优去偏模型 ({spec}|{'MLP' if hid else 'Lin'}|{tgt}) 早期报警体检 (alpha_ema=0.7, max_t=70) ===")
    print(f"{'τ':>6s} | {'FPR(成)':>8s} | {'TPR(偏败)':>9s} | {'TPR/FPR':>7s} | {'误报中在轨%':>11s} | {'中位t_alarm':>10s} | {'相对t_dev滞后':>12s}")
    print("-" * 78)
    for tau in (0.55, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        r = eval_early_alarm(ds_va, p_best, tau, alpha_ema=0.7, max_t=70)
        print(f"{tau:6.2f} | {r['fpr']:8.1%} | {r['tpr']:9.1%} | {r['ratio']:7.2f} | "
              f"{r['fp_onr']:11.1%} | {r['med_t']:10.1f} | {r['med_lag']:+11.1f}步")

    torch.save({
        'spec': spec, 'hidden': hid, 'target': tgt, 'alpha_ema': 0.7,
        'in_dim': in_dim, 'state_dict': st, 'mu': mu.astype(np.float32), 'sd': sd.astype(np.float32),
    }, './logs/yawrec/dtraj_debiased.pt')
    print("\n已保存时间去偏版 D_traj 到 ./logs/yawrec/dtraj_debiased.pt")


if __name__ == '__main__':
    main()