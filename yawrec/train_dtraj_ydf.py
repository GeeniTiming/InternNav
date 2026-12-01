import json
import os

import numpy as np
import torch

from yawrec.analyze_baseline import auroc
from yawrec.train_dtraj import (
    build_X,
    episode_ema_stats,
    fit_and_eval,
    load_l20_dataset,
    within_ep_auc,
)


def eval_threshold_w(ep_traces, ep_meta, tau, consec=1):
    """要求连续 consec 个 S2 步 EMA > tau 才触发报警。"""
    succ_tot = succ_fp = 0
    devfail_tot = devfail_tp = 0
    all_trig = all_fail_trig = 0
    rem_steps, rem_s2 = [], []
    for epk, trace in ep_traces.items():
        meta = ep_meta[epk]
        run, alarm_idx = 0, None
        for idx, (_, m) in enumerate(trace):
            run = (run + 1) if m > tau else 0
            if run >= consec:
                alarm_idx = idx
                break
        triggered = alarm_idx is not None
        if triggered:
            all_trig += 1
            if meta['success'] == 0:
                all_fail_trig += 1
        if meta['success'] == 1:
            succ_tot += 1
            if triggered:
                succ_fp += 1
        elif meta['t_dev'] is not None:
            devfail_tot += 1
            if triggered:
                devfail_tp += 1
                rem_steps.append(max(0, meta['steps'] - trace[alarm_idx][0]))
                rem_s2.append(len(trace) - alarm_idx)
    fpr = succ_fp / max(succ_tot, 1)
    tpr = devfail_tp / max(devfail_tot, 1)
    return {
        'trig': all_trig / max(len(ep_traces), 1),
        'fpr': fpr,
        'tpr': tpr,
        'ratio': tpr / max(fpr, 1e-6),
        'prec': all_fail_trig / max(all_trig, 1),
        'rem_t': float(np.median(rem_steps)) if rem_steps else 0.0,
        'rem_s2': float(np.median(rem_s2)) if rem_s2 else 0.0,
    }


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    split = json.load(open('yawrec/train_scene_split.json'))
    tr_scs, ca_scs, se_scs = set(split['train_scenes']), set(split['calib_scenes']), set(split['select_scenes'])

    ds_tr = load_l20_dataset('./logs/yawrec/s2_train_k40', tag='train')
    ds_va = load_l20_dataset('./logs/yawrec/s2_baseline', tag='val_unseen')
    m_tr = np.array([s in tr_scs for s in ds_tr['scene']])
    m_ca = np.array([s in ca_scs for s in ds_tr['scene']])
    m_se = np.array([s in se_scs for s in ds_tr['scene']])

    print("\n=== 锁定结果感知标签 y_dev_fail：模型对比（按 Select 集选优）===")
    cands = [
        ('L20_img',    0,   2e-1),
        ('L20_img',    256, 1e-2),
        ('L20_all',    0,   2e-1),
        ('L20_all',    256, 1e-2),
        ('L20_all+dz', 0,   2e-1),
        ('L20_all+dz', 256, 1e-2),
    ]
    best = None
    for spec, hid, wd in cands:
        X_all = build_X(ds_tr, spec)
        X_va = build_X(ds_va, spec)
        res = fit_and_eval(
            X_all[m_tr], ds_tr['y_dev_fail'][m_tr],
            X_all[m_se], ds_tr['y_dev_fail'][m_se],
            X_va, ds_va['y_dev_fail'],
            hidden=hid, wd=wd, device=device,
        )
        auc_dev = auroc(ds_va['y_dev'], res['p_va'])
        auc_df = auroc(ds_va['y_dev_fail'], res['p_va'])
        auc_in = within_ep_auc(ds_va['ep'], ds_va['y_dev'], res['p_va'])
        print(f"  {spec:11s} | {'MLP' if hid else 'Lin':3s} | Select={res['sel_auc']:.4f} | "
              f"val d>2m={auc_dev:.4f} | val d>2&F={auc_df:.4f} | val 轨迹内={auc_in:.4f}", flush=True)
        if best is None or res['sel_auc'] > best[0]:
            best = (res['sel_auc'], spec, hid, res, X_all)

    _, spec, hid, best_res, X_all = best
    print(f"\n>>> Select 选中最优 y_dev_fail 模型: spec={spec}, hidden={hid} (Select={best_res['sel_auc']:.4f})")

    # 校准集分布
    model, mu, sd = best_res['model'], best_res['mu'], best_res['sd']
    with torch.no_grad():
        p_ca = torch.sigmoid(model(torch.as_tensor((X_all[m_ca] - mu) / sd, dtype=torch.float32, device=device))).cpu().numpy()
    ca_full = np.zeros(len(ds_tr['t']), dtype=np.float64)
    ca_full[m_ca] = p_ca
    ca_tr = episode_ema_stats(ds_tr, ca_full, mask=m_ca, alpha_ema=0.5)
    va_tr = episode_ema_stats(ds_va, best_res['p_va'], mask=None, alpha_ema=0.5)

    ca_safe = np.array([max(m for _, m in tr) for epk, tr in ca_tr.items()
                        if ds_tr['ep_meta'][epk]['success'] == 1 and ds_tr['ep_meta'][epk]['t_dev'] is None])
    va_safe = np.array([max(m for _, m in tr) for epk, tr in va_tr.items()
                        if ds_va['ep_meta'][epk]['success'] == 1 and ds_va['ep_meta'][epk]['t_dev'] is None])
    print(f"  Calib 安全峰值: P80={np.quantile(ca_safe,0.8):.3f} P90={np.quantile(ca_safe,0.9):.3f} P95={np.quantile(ca_safe,0.95):.3f}")
    print(f"  val   安全峰值: P80={np.quantile(va_safe,0.8):.3f} P90={np.quantile(va_safe,0.9):.3f} P95={np.quantile(va_safe,0.95):.3f}")

    for W in (1, 2):
        print(f"\n=== val_unseen 早检权衡 (连续 W={W} 步 EMA > τ，红线 TPR/FPR > 4.5) ===")
        print(f"{'τ':>6s} | {'触发率':>6s} | {'FPR(成)':>8s} | {'TPR(偏败)':>9s} | {'TPR/FPR':>7s} | {'Prec':>6s} | {'剩余步/S2':>9s}")
        print("-" * 68)
        for tau in (0.60, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95):
            st = eval_threshold_w(va_tr, ds_va['ep_meta'], tau, consec=W)
            print(f"{tau:6.2f} | {st['trig']:6.1%} | {st['fpr']:8.1%} | {st['tpr']:9.1%} | "
                  f"{st['ratio']:7.2f} | {st['prec']:6.1%} | {st['rem_t']:4.0f} / {st['rem_s2']:3.1f}")

    ckpt_path = './logs/yawrec/dtraj_ydf.pt'
    torch.save({
        'spec': spec, 'hidden': hid, 'target': 'y_dev_fail', 'alpha_ema': 0.5,
        'in_dim': int(X_all.shape[1]), 'state_dict': best_res['state'],
        'mu': mu.astype(np.float32), 'sd': sd.astype(np.float32),
    }, ckpt_path)
    print(f"\n已保存强版 D_traj 权重到 {ckpt_path}")


if __name__ == '__main__':
    main()