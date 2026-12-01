import json

import numpy as np
import torch

from yawrec.analyze_baseline import auroc
from yawrec.train_dtraj import DTrajNet, build_X, episode_ema_stats, load_l20_dataset


def get_logits(ck, ds, device='cuda'):
    net = DTrajNet(ck['in_dim'], hidden=ck['hidden']).to(device).eval()
    net.load_state_dict(ck['state_dict'])
    X = build_X(ds, ck['spec'])
    mu = torch.as_tensor(ck['mu'], dtype=torch.float32, device=device)
    sd = torch.as_tensor(ck['sd'], dtype=torch.float32, device=device)
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 4096):
            xb = (torch.as_tensor(X[i:i+4096], dtype=torch.float32, device=device) - mu) / sd
            outs.append(net(xb).cpu().numpy())
    return np.concatenate(outs, axis=0)


def fit_safe_baseline(t_arr, logit_arr, safe_mask):
    """在 Calib 安全步 (t>=10) 上拟合 logit 关于 log(1+t) 的线性基线 mu(t) 和标准差 sd。"""
    m = safe_mask & (t_arr >= 10)
    x = np.log1p(t_arr[m].astype(np.float64))
    y = logit_arr[m].astype(np.float64)
    b, a = np.polyfit(x, y, 1)  # y ≈ a + b * log(1+t)
    resid = y - (a + b * x)
    sd = float(np.std(resid))
    return float(a), float(b), max(sd, 1e-3)


def eval_zscore_alarm(ds_va, z_va, tau_z, alpha_ema=0.6, min_t=12, max_t=65, consec=1):
    # 对 t < min_t 置为 -99 不参与触发，EMA 正常更新
    tr = episode_ema_stats(ds_va, z_va, alpha_ema=alpha_ema)
    dref_map = {(ds_va['ep'][i], int(ds_va['t'][i])): float(ds_va['dref'][i]) for i in range(len(ds_va['t']))}
    succ_tot = succ_fp = succ_fp_onr = 0
    df_tot = df_tp = 0
    all_trig = all_fail_trig = 0
    lags, alarm_ts, rem_steps = [], [], []
    for epk, seq in tr.items():
        meta = ds_va['ep_meta'][epk]
        run, hit = 0, None
        for t, m in seq:
            if t < min_t or t > max_t:
                run = 0
                continue
            run = (run + 1) if m > tau_z else 0
            if run >= consec:
                hit = (t, m)
                break
        if hit is not None:
            all_trig += 1
            if meta['success'] == 0:
                all_fail_trig += 1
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
                rem_steps.append(max(0, meta['steps'] - hit[0]))
    fpr = succ_fp / max(succ_tot, 1)
    tpr = df_tp / max(df_tot, 1)
    return {
        'trig': all_trig,
        'fpr': fpr, 'tpr': tpr, 'ratio': tpr / max(fpr, 1e-6),
        'prec': all_fail_trig / max(all_trig, 1),
        'fp_onr': succ_fp_onr / max(succ_fp, 1),
        'med_t': float(np.median(alarm_ts)) if alarm_ts else 0.0,
        'med_lag': float(np.median(lags)) if lags else 0.0,
        'med_rem': float(np.median(rem_steps)) if rem_steps else 0.0,
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    split = json.load(open('yawrec/train_scene_split.json'))
    ca_scs = set(split['calib_scenes'])

    ds_tr = load_l20_dataset('./logs/yawrec/s2_train_k40', tag='train')
    ds_va = load_l20_dataset('./logs/yawrec/s2_baseline', tag='val_unseen')
    ck = torch.load('./logs/yawrec/dtraj_ydf.pt', map_location='cpu', weights_only=False)

    lg_tr = get_logits(ck, ds_tr, device=device)
    lg_va = get_logits(ck, ds_va, device=device)

    m_ca_safe = np.array([s in ca_scs for s in ds_tr['scene']]) & (ds_tr['dref'] <= 2.0) & (ds_tr['fail'] < 0.5)
    m_va_safe = (ds_va['dref'] <= 2.0) & (ds_va['fail'] < 0.5)

    print("\n=== 1. 看清“水位线漂移”：安全在轨步的 logit 均值随步数 t 的变化 ===")
    for lo, hi in [(0, 12), (12, 25), (25, 40), (40, 55), (55, 75), (75, 120)]:
        mc = m_ca_safe & (ds_tr['t'] >= lo) & (ds_tr['t'] < hi)
        mv = m_va_safe & (ds_va['t'] >= lo) & (ds_va['t'] < hi)
        mv_dev = (ds_va['y_dev_fail'] > 0.5) & (ds_va['t'] >= lo) & (ds_va['t'] < hi)
        print(f"  t∈[{lo:3d},{hi:3d}): Calib安全={lg_tr[mc].mean() if mc.any() else np.nan:+6.2f} | "
              f"val安全={lg_va[mv].mean() if mv.any() else np.nan:+6.2f} | "
              f"val偏航败={lg_va[mv_dev].mean() if mv_dev.any() else np.nan:+6.2f}")

    # 严格只在 Calib 安全步拟合水位线 a + b*log(1+t)
    a, b, sd = fit_safe_baseline(ds_tr['t'], lg_tr, m_ca_safe)
    print(f"\n>>> Calib 安全基线拟合: logit_safe(t) = {a:+.3f} {b:+.3f}*log(1+t), sd={sd:.3f}")

    z_tr = (lg_tr - (a + b * np.log1p(ds_tr['t']))) / sd
    z_va = (lg_va - (a + b * np.log1p(ds_va['t']))) / sd
    m12 = ds_va['t'] >= 12
    print(f"    去水位后全局 AUROC (t>=12): d>2m={auroc(ds_va['y_dev'][m12], z_va[m12]):.4f} | "
          f"d>2&F={auroc(ds_va['y_dev_fail'][m12], z_va[m12]):.4f}")

    for max_t, consec in [(60, 1), (999, 1), (60, 2)]:
        print(f"\n=== 2. 去水位 z-score 早期报警体检 (min_t=12, max_t={max_t}, W={consec}, alpha_ema=0.6) ===")
        print(f"{'τ_z':>5s} | {'触发数':>5s} | {'FPR(成)':>7s} | {'TPR(偏败)':>9s} | {'TPR/FPR':>7s} | {'Prec':>6s} | {'误报在轨%':>9s} | {'中位t':>5s} | {'滞后步':>7s} | {'剩余步':>5s}")
        print("-" * 92)
        for tz in (1.5, 2.0, 2.5, 3.0, 3.5, 4.0):
            r = eval_zscore_alarm(ds_va, z_va, tz, alpha_ema=0.6, min_t=12, max_t=max_t, consec=consec)
            print(f"{tz:5.1f} | {r['trig']:5d} | {r['fpr']:7.1%} | {r['tpr']:9.1%} | {r['ratio']:7.2f} | "
                  f"{r['prec']:6.1%} | {r['fp_onr']:9.1%} | {r['med_t']:5.1f} | {r['med_lag']:+6.1f} | {r['med_rem']:5.1f}")


if __name__ == '__main__':
    main()