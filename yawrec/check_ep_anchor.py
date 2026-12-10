import json
import numpy as np
import torch

from yawrec.analyze_baseline import auroc
from yawrec.train_dtraj import DTrajNet, build_X, episode_ema_stats
from yawrec.train_dtraj_v2 import (
    concat_ds, fit_time_norm_calib, load_l20_with_dgeo, predict_raw, subset_ds, train_probe,
)


def apply_ep_anchor(ds, raw_scores, gamma=1.0, anchor_max_t=8):
    """严格因果的轨迹起点锚定：仅用每条轨迹 t<=anchor_max_t 的前 1-2 个 S2 步均值作为该房间的在轨基准。"""
    by_ep = {}
    for i, epk in enumerate(ds['ep']):
        by_ep.setdefault(epk, []).append((int(ds['t'][i]), float(raw_scores[i])))
    ep_anc = {}
    for epk, pts in by_ep.items():
        early = [s for t, s in pts if t <= anchor_max_t]
        ep_anc[epk] = float(np.mean(early)) if early else pts[0][1]
    out = np.empty_like(raw_scores, dtype=np.float64)
    for i, epk in enumerate(ds['ep']):
        out[i] = float(raw_scores[i]) - gamma * ep_anc[epk]
    return out


def eval_anchored_curve(ds_ca, sc_ca, ds_va, sc_va, alpha_ema=0.6, min_t=12):
    # 在 Calib(6) 安全步 (t>=min_t) 上拟合时间水位线
    m_ca = ds_ca['t'] >= min_t
    a, b, sd = fit_time_norm_calib(sc_ca[m_ca], ds_ca['t'][m_ca], ds_ca['dgeo'][m_ca], ds_ca['fail'][m_ca])
    z_ca = (sc_ca - (a + b * np.log1p(ds_ca['t']))) / sd
    z_va = (sc_va - (a + b * np.log1p(ds_va['t']))) / sd

    ca_tr = episode_ema_stats(ds_ca, z_ca, alpha_ema=alpha_ema)
    va_tr = episode_ema_stats(ds_va, z_va, alpha_ema=alpha_ema)

    ca_peaks = np.array([
        max((m for t, m in tr if t >= min_t), default=-99.0)
        for epk, tr in ca_tr.items()
        if ds_ca['ep_meta'][epk]['success'] == 1 and ds_ca['ep_meta'][epk]['t_dev_geo'] is None
    ])
    ca_peaks = ca_peaks[ca_peaks > -50]

    def eval_at(tau):
        n_succ = fp = n_df = tp = n_trig = n_fail_trig = fp_onroute = 0
        lags = []
        for epk, tr in va_tr.items():
            meta = ds_va['ep_meta'][epk]
            hit = next(((t, m) for t, m in tr if t >= min_t and m > tau), None)
            if hit is not None:
                n_trig += 1
                t_hit = hit[0]
                if meta['success'] == 0:
                    n_fail_trig += 1
                else:
                    fp += 1
                    if meta['t_to_dg'].get(t_hit, 0.0) <= 2.0:
                        fp_onroute += 1
                if meta['success'] == 0 and meta['t_dev_geo'] is not None:
                    tp += 1
                    lags.append(t_hit - meta['t_dev_geo'])
            if meta['success'] == 1:
                n_succ += 1
            elif meta['t_dev_geo'] is not None:
                n_df += 1
        fpr = fp / max(1, n_succ)
        tpr = tp / max(1, n_df)
        return dict(
            tau=tau, trig=n_trig, fpr=fpr, tpr=tpr,
            ratio=tpr / max(1e-6, fpr), prec=n_fail_trig / max(1, n_trig),
            onr=fp_onroute / max(1, fp), lag=float(np.median(lags)) if lags else float('nan'),
        )

    rows = []
    for q_name, alpha in [('Calib P90', 0.10), ('Calib P95', 0.05)]:
        q = min(1.0, np.ceil((len(ca_peaks) + 1) * (1.0 - alpha)) / len(ca_peaks))
        rows.append((q_name, eval_at(float(np.quantile(ca_peaks, q)))))
    for tz in (2.0, 2.5, 3.0):
        rows.append((f'τ_z={tz:.1f}', eval_at(tz)))
    return (a, b, sd), z_va, rows


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sp = json.load(open('yawrec/train_scene_split.json'))
    tr_scs, se_scs, ca_scs = set(sp['train_scenes']), set(sp['select_scenes']), set(sp['calib_scenes'])

    ds_k40 = load_l20_with_dgeo('./logs/yawrec/s2_train_k40', './logs/yawrec/dgeo_train_k40.json', tag='nat')
    ds_pert = load_l20_with_dgeo(
        './logs/yawrec/s2_train_perturb', './logs/yawrec/dgeo_train_perturb.json',
        tag='pert', allowed_scenes=tr_scs, mask_pert_margin=4,
    )
    ds_va = load_l20_with_dgeo('./logs/yawrec/s2_baseline', './logs/yawrec/dgeo_val.json', tag='val')
    ds_tr_mix = concat_ds(subset_ds(ds_k40, np.array([s in tr_scs for s in ds_k40['scene']])), ds_pert)
    ds_sel = subset_ds(ds_k40, np.array([s in se_scs for s in ds_k40['scene']]))
    ds_ca = subset_ds(ds_k40, np.array([s in ca_scs for s in ds_k40['scene']]))

    # 1. 加载旧锚点 dtraj_ydf.pt 与刚保存的 dtraj_v2_geo.pt (2d)，再快速重训 (2b) 与 (2f)
    models = []
    for label, path in [('(0) 旧锚点 dtraj_ydf.pt', './logs/yawrec/dtraj_ydf.pt'),
                        ('(2d) 新 L20_all+dz|y_dev', './logs/yawrec/dtraj_v2_geo.pt')]:
        ck = torch.load(path, map_location='cpu', weights_only=False)
        net = DTrajNet(ck['in_dim'], hidden=ck['hidden']).to(device)
        net.load_state_dict(ck['state_dict'])
        models.append((
            label,
            predict_raw(net, build_X(ds_sel, ck['spec']), ck['mu'], ck['sd'], device=device),
            predict_raw(net, build_X(ds_ca, ck['spec']), ck['mu'], ck['sd'], device=device),
            predict_raw(net, build_X(ds_va, ck['spec']), ck['mu'], ck['sd'], device=device),
        ))

    for label, spec, mode, tgt in [
        ('(2b) 新 L20_img|y_dev_fail', 'L20_img', 'bce', 'y_dev_fail'),
        ('(2f) 新 L20_all+dz|reg_dgeo', 'L20_all+dz', 'reg', 'reg_dgeo'),
    ]:
        X_tr, X_sel, X_ca, X_va = [build_X(d, spec) for d in (ds_tr_mix, ds_sel, ds_ca, ds_va)]
        y_tr = ds_tr_mix['y_dev_fail'] if tgt == 'y_dev_fail' else ds_tr_mix['y_dev']
        y_se = ds_sel['y_dev_fail'] if tgt == 'y_dev_fail' else ds_sel['y_dev']
        net, _, mu, sd, _ = train_probe(X_tr, y_tr, ds_tr_mix['dgeo'], X_sel, y_se, mode=mode, device=device)
        models.append((
            label,
            predict_raw(net, X_sel, mu, sd, device=device),
            predict_raw(net, X_ca, mu, sd, device=device),
            predict_raw(net, X_va, mu, sd, device=device),
        ))

    # 2. 测试不同收缩系数 gamma (0.0=无锚定, 0.5, 0.75, 1.0=完全减起点)
    m_sel_12 = ds_sel['t'] >= 12
    m_va_12 = ds_va['t'] >= 12
    print('\n=== 1. 因果起点锚定 (s(t) - γ·s_anchor) 对跨场景 AUROC (t>=12) 的提升 ===')
    print(f"{'模型':28s} | {'γ':>4s} | {'Sel d>2':>7s} | {'val d>2':>7s} | {'val d&F':>7s} | {'Calib P95 -> FPR / TPR / Ratio / 在轨误报% / 滞后'}")
    print('-' * 112)
    for label, r_sel, r_ca, r_va in models:
        for gamma in (0.0, 0.5, 0.75, 1.0):
            s_sel = apply_ep_anchor(ds_sel, r_sel, gamma=gamma)
            s_ca = apply_ep_anchor(ds_ca, r_ca, gamma=gamma)
            s_va = apply_ep_anchor(ds_va, r_va, gamma=gamma)
            _, z_va, rows = eval_anchored_curve(ds_ca, s_ca, ds_va, s_va, alpha_ema=0.6, min_t=12)
            # 用 Calib P95 零偷看点对比
            p95 = dict(rows)['Calib P95']
            auc_s = auroc(ds_sel['y_dev'][m_sel_12], s_sel[m_sel_12])
            auc_v1 = auroc(ds_va['y_dev'][m_va_12], z_va[m_va_12])
            auc_v2 = auroc(ds_va['y_dev_fail'][m_va_12], z_va[m_va_12])
            print(f"{label:28s} | {gamma:4.2f} | {auc_s:7.4f} | {auc_v1:7.4f} | {auc_v2:7.4f} | "
                  f"τ={p95['tau']:4.2f} trig={p95['trig']:3d} FPR={p95['fpr']*100:4.1f}% TPR={p95['tpr']*100:4.1f}% "
                  f"R={p95['ratio']:4.2f} 误轨={p95['onr']*100:4.1f}% lag={p95['lag']:+4.1f}")
        print('-' * 112)


if __name__ == '__main__':
    main()