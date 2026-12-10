import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from yawrec.analyze_baseline import auroc, load_episodes
from yawrec.train_dtraj import DTrajNet, L20_KEYS, build_X, episode_ema_stats, within_ep_auc


def load_l20_with_dgeo(data_dir, dgeo_json, tag='', allowed_scenes=None, mask_pert_margin=4):
    """加载某目录所有正常平视 S2 步的 L20 特征，对齐 NavMesh 精确 d_geo，并对扰动轨迹做防作弊屏蔽。"""
    t0 = time.time()
    eps = load_episodes(data_dir)
    dgeo_map = json.load(open(dgeo_json))

    feats = {k: [] for k in L20_KEYS}
    dz_map = {k: [] for k in L20_KEYS}
    sc_l, ep_l, t_l, dgeo_l, dref_l, fail_l = [], [], [], [], [], []
    ep_meta = {}

    for ei, e in enumerate(eps):
        sc, eid = e['scene_id'], int(e['episode_id'])
        if allowed_scenes is not None and sc not in allowed_scenes:
            continue
        ckey = f'{sc}:{eid}'
        if ckey not in dgeo_map:
            continue
        zp = os.path.join(data_dir, 'zfeat', f'{sc}_{eid:04d}.npz')
        if not os.path.exists(zp):
            continue

        grec = dgeo_map[ckey]
        t_to_dg = dict(zip(grec['t'], grec['d_geo']))
        s2m = {int(s['t']): s for s in e['steps_log'] if s.get('s2') and s.get('hist') is not None}

        pert_t0 = int(e.get('pert_t0', -1))
        pert_t1 = int(e.get('pert_t1', -1))

        with np.load(zp) as z:
            zt, zld = z['t'], z['lookdown']
            raw_valid = [i for i in range(len(zt)) if (not bool(zld[i])) and (int(zt[i]) in s2m)]
            if not raw_valid:
                continue

            # 先计算 dz，并对跨越扰动窗口的首步把 dz 置零（防跨步跳变泄露扰动边界）
            arr_k = {k: z[k][raw_valid].astype(np.float32) for k in L20_KEYS}
            dz_k = {}
            valid_ts = [int(zt[i]) for i in raw_valid]
            for k in L20_KEYS:
                arr = arr_k[k]
                dz = np.zeros_like(arr)
                if len(arr) > 1:
                    dz[1:] = arr[1:] - arr[:-1]
                    if pert_t0 >= 0:
                        for j in range(1, len(valid_ts)):
                            if valid_ts[j - 1] <= pert_t1 < valid_ts[j]:
                                dz[j] = 0.0
                dz_k[k] = dz

            # 防作弊屏蔽：剔除 [pert_t0, pert_t1 + mask_pert_margin] 内的过渡步
            keep = [
                j for j, t in enumerate(valid_ts)
                if not (pert_t0 >= 0 and pert_t0 <= t <= pert_t1 + mask_pert_margin)
            ]
            if not keep:
                continue

            for k in L20_KEYS:
                feats[k].append(arr_k[k][keep])
                dz_map[k].append(dz_k[k][keep])

        # 区分来源避免 ep key 冲突
        epk = (tag, sc, eid)
        ep_meta[epk] = {
            'scene': sc,
            'success': int(e['success'] == 1.0),
            'steps': int(e['steps']),
            't_dev_geo': grec['t_dev_geo'],
            't_to_dg': t_to_dg,
        }
        for j in keep:
            t = valid_ts[j]
            s = s2m[t]
            dg = float(t_to_dg.get(t, s['d_ref']))
            if not np.isfinite(dg):
                dg = float(s['d_ref'])
            sc_l.append(sc)
            ep_l.append(epk)
            t_l.append(t)
            dgeo_l.append(dg)
            dref_l.append(float(s['d_ref']))
            fail_l.append(int(e['success'] != 1.0))

    for k in L20_KEYS:
        feats[k] = np.concatenate(feats[k], axis=0)
        dz_map[k] = np.concatenate(dz_map[k], axis=0)
    dgeo = np.asarray(dgeo_l, dtype=np.float32)
    fail = np.asarray(fail_l, dtype=np.float32)
    print(f'[{tag:10s}] 加载 {len(ep_meta):4d} 条 / {len(t_l):5d} S2步 | '
          f'd_geo>2m={int((dgeo>2).sum()):5d} ({(dgeo>2).mean()*100:4.1f}%) | '
          f'd_geo>2&F={int(((dgeo>2)&(fail>0.5)).sum()):5d} ({((dgeo>2)&(fail>0.5)).mean()*100:4.1f}%) '
          f'({time.time()-t0:.1f}s)', flush=True)
    return {
        'feats': feats, 'dz': dz_map,
        'scene': np.asarray(sc_l), 'ep': ep_l, 't': np.asarray(t_l, dtype=np.int32),
        'dgeo': dgeo, 'dref': np.asarray(dref_l, dtype=np.float32), 'fail': fail,
        'y_dev': (dgeo > 2.0).astype(np.float32),
        'y_dev_fail': ((dgeo > 2.0) & (fail > 0.5)).astype(np.float32),
        'ep_meta': ep_meta,
    }


def concat_ds(ds_a, ds_b):
    out = {
        'feats': {k: np.concatenate([ds_a['feats'][k], ds_b['feats'][k]], axis=0) for k in L20_KEYS},
        'dz': {k: np.concatenate([ds_a['dz'][k], ds_b['dz'][k]], axis=0) for k in L20_KEYS},
        'scene': np.concatenate([ds_a['scene'], ds_b['scene']]),
        'ep': ds_a['ep'] + ds_b['ep'],
        't': np.concatenate([ds_a['t'], ds_b['t']]),
        'dgeo': np.concatenate([ds_a['dgeo'], ds_b['dgeo']]),
        'dref': np.concatenate([ds_a['dref'], ds_b['dref']]),
        'fail': np.concatenate([ds_a['fail'], ds_b['fail']]),
        'y_dev': np.concatenate([ds_a['y_dev'], ds_b['y_dev']]),
        'y_dev_fail': np.concatenate([ds_a['y_dev_fail'], ds_b['y_dev_fail']]),
        'ep_meta': {**ds_a['ep_meta'], **ds_b['ep_meta']},
    }
    return out


def predict_raw(model, X, mu, sd, device='cuda', bs=4096):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.as_tensor((X[i:i + bs] - mu) / sd, dtype=torch.float32, device=device)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out, axis=0)


def train_probe(X_tr, y_tr, dgeo_tr, X_sel, y_sel_eval, mode='bce', hidden=256, wd=2e-2, lr=3e-4, epochs=22, batch=512, device='cuda'):
    """mode='bce' 用均衡采样 BCE；mode='reg' 用均衡采样 SmoothL1 回归 clip(d_geo, 0, 6)。"""
    torch.manual_seed(42)
    np.random.seed(42)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-5)

    Xtr_t = torch.as_tensor((X_tr - mu) / sd, dtype=torch.float32, device=device)
    if mode == 'reg':
        target_t = torch.as_tensor(np.clip(dgeo_tr, 0.0, 6.0), dtype=torch.float32, device=device)
        pos_idx = np.where(dgeo_tr > 2.0)[0]
        neg_idx = np.where(dgeo_tr <= 2.0)[0]
        loss_fn = nn.SmoothL1Loss(beta=0.5)
    else:
        target_t = torch.as_tensor(y_tr, dtype=torch.float32, device=device)
        pos_idx = np.where(y_tr > 0.5)[0]
        neg_idx = np.where(y_tr <= 0.5)[0]
        loss_fn = nn.BCEWithLogitsLoss()

    steps_per_ep = max(20, min(160, int(len(pos_idx) * 2 // batch)))
    model = DTrajNet(X_tr.shape[1], hidden=hidden, dropout=0.5).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_sel, best_st = -1.0, None
    for _ in range(epochs):
        model.train()
        for _ in range(steps_per_ep):
            p_i = np.random.choice(pos_idx, size=batch // 2, replace=True)
            n_i = np.random.choice(neg_idx, size=batch // 2, replace=True)
            idx = np.concatenate([p_i, n_i])
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), target_t[idx])
            loss.backward()
            opt.step()
        sched.step()
        sel_sc = predict_raw(model, X_sel, mu, sd, device=device)
        auc_sel = auroc(y_sel_eval, sel_sc)
        if auc_sel > best_sel:
            best_sel = auc_sel
            best_st = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_st)
    return model, best_st, mu, sd, best_sel


def fit_time_norm_calib(raw_ca, t_ca, dgeo_ca, fail_ca):
    """严格只在 Calib(6) 的安全步 (d_geo<=2m 且轨迹成功) 上拟合时间水位线 a + b*log1p(t) 与标准差 sd。"""
    safe = (dgeo_ca <= 2.0) & (fail_ca < 0.5)
    lt = np.log1p(t_ca[safe].astype(np.float64))
    y = raw_ca[safe].astype(np.float64)
    A = np.stack([np.ones_like(lt), lt], axis=1)
    ab, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - (ab[0] + ab[1] * lt)
    sd = max(float(np.std(resid)), 1e-4)
    return float(ab[0]), float(ab[1]), sd


def eval_znorm_curve(ds_ca, raw_ca, ds_va, raw_va, alpha_ema=0.6, min_t=12):
    a, b, sd = fit_time_norm_calib(raw_ca, ds_ca['t'], ds_ca['dgeo'], ds_ca['fail'])
    z_ca = (raw_ca - (a + b * np.log1p(ds_ca['t']))) / sd
    z_va = (raw_va - (a + b * np.log1p(ds_va['t']))) / sd

    ca_tr = episode_ema_stats(ds_ca, z_ca, alpha_ema=alpha_ema)
    va_tr = episode_ema_stats(ds_va, z_va, alpha_ema=alpha_ema)

    # Calib 6 场景安全成功轨迹峰值（用于零偷看分位数标定）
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
                    dg_hit = meta['t_to_dg'].get(t_hit, 0.0)
                    if dg_hit <= 2.0:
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
        ratio = tpr / max(1e-6, fpr)
        prec = n_fail_trig / max(1, n_trig)
        onr = fp_onroute / max(1, fp)
        lag = float(np.median(lags)) if lags else float('nan')
        return dict(tau=tau, trig=n_trig, fpr=fpr, tpr=tpr, ratio=ratio, prec=prec, onr=onr, lag=lag)

    rows = []
    for q_name, alpha in [('Calib P90', 0.10), ('Calib P95', 0.05)]:
        q = min(1.0, np.ceil((len(ca_peaks) + 1) * (1.0 - alpha)) / len(ca_peaks))
        rows.append((q_name, eval_at(float(np.quantile(ca_peaks, q)))))
    for tz in (2.0, 2.5, 3.0):
        rows.append((f'τ_z={tz:.1f}', eval_at(tz)))
    return (a, b, sd), rows


def subset_ds(ds, mask):
    idx = np.where(mask)[0]
    ep_sub = [ds['ep'][i] for i in idx]
    ep_set = set(ep_sub)
    return {
        'feats': {k: ds['feats'][k][idx] for k in L20_KEYS},
        'dz': {k: ds['dz'][k][idx] for k in L20_KEYS},
        'scene': ds['scene'][idx],
        'ep': ep_sub,
        't': ds['t'][idx],
        'dgeo': ds['dgeo'][idx],
        'dref': ds['dref'][idx],
        'fail': ds['fail'][idx],
        'y_dev': ds['y_dev'][idx],
        'y_dev_fail': ds['y_dev_fail'][idx],
        'ep_meta': {k: v for k, v in ds['ep_meta'].items() if k in ep_set},
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    sp = json.load(open('yawrec/train_scene_split.json'))
    tr_scs, se_scs, ca_scs = set(sp['train_scenes']), set(sp['select_scenes']), set(sp['calib_scenes'])

    print('=== 1. 加载全量 L20 + NavMesh 测地真值 ===', flush=True)
    ds_k40 = load_l20_with_dgeo('./logs/yawrec/s2_train_k40', './logs/yawrec/dgeo_train_k40.json', tag='nat')
    ds_pert = load_l20_with_dgeo(
        './logs/yawrec/s2_train_perturb', './logs/yawrec/dgeo_train_perturb.json',
        tag='pert', allowed_scenes=tr_scs, mask_pert_margin=4,
    )
    ds_va = load_l20_with_dgeo('./logs/yawrec/s2_baseline', './logs/yawrec/dgeo_val.json', tag='val')

    ds_tr_nat = subset_ds(ds_k40, np.array([s in tr_scs for s in ds_k40['scene']]))
    ds_sel = subset_ds(ds_k40, np.array([s in se_scs for s in ds_k40['scene']]))
    ds_ca = subset_ds(ds_k40, np.array([s in ca_scs for s in ds_k40['scene']]))
    ds_tr_mix = concat_ds(ds_tr_nat, ds_pert)

    # 先测旧基线 dtraj_ydf.pt 作为锚点
    ck_old = torch.load('./logs/yawrec/dtraj_ydf.pt', map_location='cpu', weights_only=False)
    net_old = DTrajNet(ck_old['in_dim'], hidden=ck_old['hidden']).to(device)
    net_old.load_state_dict(ck_old['state_dict'])
    raw_sel_old = predict_raw(net_old, build_X(ds_sel, ck_old['spec']), ck_old['mu'], ck_old['sd'], device=device)
    raw_ca_old = predict_raw(net_old, build_X(ds_ca, ck_old['spec']), ck_old['mu'], ck_old['sd'], device=device)
    raw_va_old = predict_raw(net_old, build_X(ds_va, ck_old['spec']), ck_old['mu'], ck_old['sd'], device=device)

    print('\n=== 2. 步级 AUROC 横评（全部按 NavMesh d_geo>2m 真值评估）===')
    hdr = f"{'方案 (数据 | 特征 | 目标)':42s} | {'Sel d>2':>7s} | {'Sel d&F':>7s} | {'val d>2':>7s} | {'val d&F':>7s} | {'val轨内':>7s}"
    print(hdr)
    print('-' * len(hdr), flush=True)

    def show_row(name, r_sel, r_va):
        s1 = auroc(ds_sel['y_dev'], r_sel)
        s2 = auroc(ds_sel['y_dev_fail'], r_sel)
        v1 = auroc(ds_va['y_dev'], r_va)
        v2 = auroc(ds_va['y_dev_fail'], r_va)
        vi = within_ep_auc(ds_va['ep'], ds_va['y_dev'], r_va)
        print(f'{name:42s} | {s1:7.4f} | {s2:7.4f} | {v1:7.4f} | {v2:7.4f} | {vi:7.4f}', flush=True)
        return s1, s2

    show_row('(0) 旧锚点 dtraj_ydf.pt (欧氏, 120自然败)', raw_sel_old, raw_va_old)

    exps = [
        ('(1a) 仅自然49 | L20_img    | y_dev',      ds_tr_nat, 'L20_img',    'bce', 'y_dev'),
        ('(1b) 仅自然49 | L20_all+dz | y_dev_fail', ds_tr_nat, 'L20_all+dz', 'bce', 'y_dev_fail'),
        ('(2a) 自然+扰动 | L20_img    | y_dev',     ds_tr_mix, 'L20_img',    'bce', 'y_dev'),
        ('(2b) 自然+扰动 | L20_img    | y_dev_fail',ds_tr_mix, 'L20_img',    'bce', 'y_dev_fail'),
        ('(2c) 自然+扰动 | L20_img    | reg_dgeo',  ds_tr_mix, 'L20_img',    'reg', 'reg_dgeo'),
        ('(2d) 自然+扰动 | L20_all+dz | y_dev',     ds_tr_mix, 'L20_all+dz', 'bce', 'y_dev'),
        ('(2e) 自然+扰动 | L20_all+dz | y_dev_fail',ds_tr_mix, 'L20_all+dz', 'bce', 'y_dev_fail'),
        ('(2f) 自然+扰动 | L20_all+dz | reg_dgeo',  ds_tr_mix, 'L20_all+dz', 'reg', 'reg_dgeo'),
    ]

    results = [('(0) 旧锚点 dtraj_ydf.pt', None, None, None, None, None, raw_ca_old, raw_va_old)]
    best_sel_score = -1.0
    best_pack = None

    for name, ds_tr, spec, mode, tgt in exps:
        X_tr = build_X(ds_tr, spec)
        X_sel = build_X(ds_sel, spec)
        X_ca = build_X(ds_ca, spec)
        X_va = build_X(ds_va, spec)
        y_tr = ds_tr['y_dev'] if tgt == 'y_dev' else ds_tr['y_dev_fail']
        y_sel_eval = ds_sel['y_dev_fail'] if tgt == 'y_dev_fail' else ds_sel['y_dev']
        model, st, mu, sd, _ = train_probe(
            X_tr, y_tr, ds_tr['dgeo'], X_sel, y_sel_eval,
            mode=mode, hidden=256, wd=2e-2, lr=3e-4, epochs=22, device=device,
        )
        r_sel = predict_raw(model, X_sel, mu, sd, device=device)
        r_ca = predict_raw(model, X_ca, mu, sd, device=device)
        r_va = predict_raw(model, X_va, mu, sd, device=device)
        s1, s2 = show_row(name, r_sel, r_va)
        sel_key = 0.5 * (s1 + s2)
        results.append((name, spec, mode, tgt, st, (mu, sd), r_ca, r_va))
        if '自然+扰动' in name and sel_key > best_sel_score:
            best_sel_score = sel_key
            best_pack = (name, spec, mode, tgt, st, mu, sd, r_ca, r_va)

    print('\n=== 3. Calib(6) 去水位后的全量 1839 条早期报警对比（NavMesh 测地真值）===')
    # 对比旧锚点 vs Select 最优新模型（以及全部加量模型里最好的 L20_img 与 L20_all+dz）
    to_show = [results[0]]
    for item in results[1:]:
        if item[0] == best_pack[0] or item[0] in (
            '(2a) 自然+扰动 | L20_img    | y_dev',
            '(2c) 自然+扰动 | L20_img    | reg_dgeo',
            '(2d) 自然+扰动 | L20_all+dz | y_dev',
            '(2e) 自然+扰动 | L20_all+dz | y_dev_fail',
        ):
            if item[0] not in [x[0] for x in to_show]:
                to_show.append(item)

    for name, spec, mode, tgt, st, musd, r_ca, r_va in to_show:
        tn, rows = eval_znorm_curve(ds_ca, r_ca, ds_va, r_va, alpha_ema=0.6, min_t=12)
        print(f'\n[{name}]  Calib水位=(a={tn[0]:.3f}, b={tn[1]:.3f}, sd={tn[2]:.3f})')
        for rname, d in rows:
            print(f"  {rname:10s} (τ={d['tau']:5.2f}) | 触发={d['trig']:4d} | FPR(成)={d['fpr']*100:5.1f}% | "
                  f"TPR(偏败)={d['tpr']*100:5.1f}% | TPR/FPR={d['ratio']:5.2f} | Prec={d['prec']*100:5.1f}% | "
                  f"误报在轨={d['onr']*100:5.1f}% | 滞后={d['lag']:+5.1f}步")

    # 保存 Select(6) 最优新模型（100% 零偷看 val_unseen）
    bname, bspec, bmode, btgt, bst, bmu, bsd, b_ca, b_va = best_pack
    tn_best, _ = eval_znorm_curve(ds_ca, b_ca, ds_va, b_va, alpha_ema=0.6, min_t=12)
    out_pt = './logs/yawrec/dtraj_v2_geo.pt'
    torch.save({
        'name': bname, 'spec': bspec, 'hidden': 256, 'target': btgt, 'mode': bmode,
        'alpha_ema': 0.6, 'in_dim': int(bmu.shape[1]), 'state_dict': bst,
        'mu': bmu.astype(np.float32), 'sd': bsd.astype(np.float32),
        'time_norm': tn_best,
    }, out_pt)
    print(f'\n>>> 已保存 Select(6) 最优模型到 {out_pt}: {bname} | time_norm={tn_best}')


if __name__ == '__main__':
    main()