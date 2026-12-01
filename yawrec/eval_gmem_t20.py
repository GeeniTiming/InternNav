import numpy as np
import torch
import torch.nn as nn

from yawrec.analyze_baseline import auroc, first_sustained_dev, load_episodes, motion_steps
from yawrec.check_time_norm import get_logits
from yawrec.probe_zfeat import ridge_cv_fast, scene_folds
from yawrec.train_dtraj import episode_ema_stats, load_l20_dataset

CALIB_NORM = (-6.119, 1.148, 1.258)


def action_type_vec(out_str):
    out_str = (out_str or '').strip()
    is_stop = float('STOP' in out_str.upper())
    is_ld = float('↓' in out_str)
    is_fwd = float('↑' in out_str)
    is_turn = float(('←' in out_str) or ('→' in out_str))
    return [is_stop, is_ld, is_fwd, is_turn]


def mlp_cv_scores(X_np, y_dspl, y_bin, folds, epochs=30, wd=1e-1, device='cuda'):
    """轻量 MLP 门控 (<1M 参数)，按留场景 5 折输出 OOF 预测 ΔSPL。"""
    oof = np.zeros(len(y_dspl), dtype=np.float64)
    for f in np.unique(folds):
        torch.manual_seed(42 + int(f))
        tr = folds != f
        va = ~tr
        mu = X_np[tr].mean(0, keepdims=True)
        sd = np.maximum(X_np[tr].std(0, keepdims=True), 1e-5)
        Xtr = torch.as_tensor((X_np[tr] - mu) / sd, dtype=torch.float32, device=device)
        Xva = torch.as_tensor((X_np[va] - mu) / sd, dtype=torch.float32, device=device)
        # 用加权 MSE 回归 ΔSPL（对决定性胜负样本 F->S / S->F 权重加倍）
        ytr = torch.as_tensor(y_dspl[tr], dtype=torch.float32, device=device)
        wtr = torch.as_tensor(np.where(y_bin[tr] >= 0, 2.5, 1.0), dtype=torch.float32, device=device)

        net = nn.Sequential(
            nn.Linear(X_np.shape[1], 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.5),
            nn.Linear(128, 1),
        ).to(device)
        opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=wd)
        for _ in range(epochs):
            net.train()
            opt.zero_grad()
            pred = net(Xtr).squeeze(-1)
            loss = (wtr * (pred - ytr) ** 2).mean()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            oof[va] = net(Xva).squeeze(-1).cpu().numpy()
    return oof


def eval_oof_policy(all_keys, B, O, ks, scores, ths=(-0.05, 0.0, 0.02, 0.05, 0.08, 0.12)):
    best = None
    for th in ths:
        pm = {k: (O[k] if scores[i] > th else B[k]) for i, k in enumerate(ks)}
        sr = float(np.mean([(pm.get(k, B[k]))['success'] for k in all_keys]))
        spl = float(np.mean([(pm.get(k, B[k]))['spl'] for k in all_keys]))
        f2s = sum(1 for i, k in enumerate(ks) if scores[i] > th and B[k]['success'] != 1 and O[k]['success'] == 1)
        s2f = sum(1 for i, k in enumerate(ks) if scores[i] > th and B[k]['success'] == 1 and O[k]['success'] != 1)
        rec = (sr, spl, th, float(np.mean(scores > th)), f2s, s2f)
        if best is None or (sr, spl) > (best[0], best[1]):
            best = rec
        print(f"    th={th:+5.2f} | RESET={np.mean(scores>th):5.1%} (救{f2s:2d}/伤{s2f:2d}, 净{f2s-s2f:+3d}) "
              f"-> 全量 SR={sr:.4f} ({sr-0.6030:+.4f})  SPL={spl:.4f} ({spl-0.5485:+.4f})")
    return best


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    B = {(e['scene_id'], int(e['episode_id'])): e for e in load_episodes('./logs/yawrec/s2_baseline')}
    O = {(e['scene_id'], int(e['episode_id'])): e for e in load_episodes('./logs/yawrec/online_dtraj_znorm_t20')}
    ds_va = load_l20_dataset('./logs/yawrec/s2_baseline', tag='val')

    # 计算每个步的 m_z
    ck = torch.load('./logs/yawrec/dtraj_ydf.pt', map_location='cpu', weights_only=False)
    a, b, sd = CALIB_NORM
    z_raw = (get_logits(ck, ds_va, device=device) - (a + b * np.log1p(ds_va['t']))) / sd
    tr_ema = episode_ema_stats(ds_va, z_raw, alpha_ema=0.6)
    ema_map = {(epk, int(t)): float(m) for epk, seq in tr_ema.items() for t, m in seq}

    ep_t_row = {}
    ep_first_row = {}
    for i in range(len(ds_va['t'])):
        epk = ds_va['ep'][i]
        t = int(ds_va['t'][i])
        ep_t_row[(epk, t)] = i
        if epk not in ep_first_row:
            ep_first_row[epk] = i

    trig = [k for k in sorted(O) if any(s.get('interv') for s in O[k]['steps_log'])]

    # 1. 解剖 639 次实际触发
    print(f"\n=== 1. znorm_t20 的 {len(trig)} 次真实在线报警解剖 ===")
    for g, fn in [
        ('F->S 救活', lambda b_, o_: b_ != 1 and o_ == 1),
        ('S->F 误伤', lambda b_, o_: b_ == 1 and o_ != 1),
        ('F->F 未救', lambda b_, o_: b_ != 1 and o_ != 1),
        ('S->S 保成', lambda b_, o_: b_ == 1 and o_ == 1),
    ]:
        ks_g = [k for k in trig if fn(B[k]['success'], O[k]['success'])]
        ss = [next(x for x in O[k]['steps_log'] if x.get('interv')) for k in ks_g]
        lags = [s['t'] - first_sustained_dev(motion_steps(B[k]), 2.0, 3) for k, s in zip(ks_g, ss)
                if first_sustained_dev(motion_steps(B[k]), 2.0, 3) is not None]
        onr = np.mean([s['d_ref'] <= 2.0 for s in ss])
        progs = [s['prog'] / max(float(np.linalg.norm(np.diff(np.asarray(O[k]['ref_path']), axis=0), axis=1).sum()), 1e-6)
                 for k, s in zip(ks_g, ss)]
        mzs = [ema_map.get((k, int(s['t'])), 2.0) for k, s in zip(ks_g, ss)]
        print(f"  {g:10s} (n={len(ks_g):3d}) | 在轨={onr:5.1%} | t={np.median([s['t'] for s in ss]):4.1f} | "
              f"d_ref={np.median([s['d_ref'] for s in ss]):.2f} | 进度={np.median(progs):.2f} | "
              f"m_z={np.median(mzs):.2f} | 滞后={np.median(lags) if lags else float('nan'):+.1f}步")

    # 2. 组装 100% 在线因果特征（不碰任何真值）
    X_l20, X_rich, X_sc = [], [], []
    y_dspl, y_bin, scs, ks = [], [], [], []
    for k in trig:
        s_o = next(x for x in O[k]['steps_log'] if x.get('interv'))
        t_int = int(s_o['t'])
        row = ep_t_row.get((k, t_int))
        if row is None:
            continue
        r0 = ep_first_row[k]
        # 基线在同一报警步的候选动作 c_t（修改历史前原本要执行的动作！）
        s_b = next((x for x in B[k]['steps_log'] if x.get('s2') and x.get('hist') is not None and int(x['t']) == t_int), None)
        out_b = s_b['out'] if s_b else ''
        ent0 = float(s_b.get('ent0', 0.0)) if s_b else 0.0
        entm = float(s_b.get('ent_m', 0.0)) if s_b else 0.0
        mz = ema_map.get((k, t_int), 2.0)

        v_l = ds_va['feats']['L20_last'][row]
        v_i = ds_va['feats']['L20_img'][row]
        v_t = ds_va['feats']['L20_txt'][row]
        v_i0 = ds_va['feats']['L20_img'][r0]
        v_t0 = ds_va['feats']['L20_txt'][r0]
        cos_i0 = float(np.dot(v_i, v_i0) / max(np.linalg.norm(v_i) * np.linalg.norm(v_i0), 1e-6))

        scal = np.array([mz, t_int / 100.0, ent0, entm, cos_i0] + action_type_vec(out_b), dtype=np.float32)
        l20_cat = np.concatenate([v_l, v_i, v_t])
        rich_cat = np.concatenate([l20_cat, v_i - v_i0, v_t - v_t0, scal])

        X_l20.append(l20_cat)
        X_rich.append(rich_cat)
        X_sc.append(scal)
        bs, os_ = int(B[k]['success'] == 1), int(O[k]['success'] == 1)
        y_bin.append(1 if (bs == 0 and os_ == 1) else (0 if (bs == 1 and os_ == 0) else -1))
        y_dspl.append(float(O[k]['spl'] - B[k]['spl']))
        scs.append(k[0])
        ks.append(k)

    X_l20 = np.stack(X_l20)
    X_rich = np.stack(X_rich)
    X_sc = np.stack(X_sc)
    y_dspl = np.asarray(y_dspl, dtype=np.float32)
    y_bin = np.asarray(y_bin)
    folds = scene_folds(scs, 5)
    dec = y_bin >= 0
    all_keys = sorted(B)

    print(f"\n=== 2. 11 未见场景 5 折 G_mem 门控效果 (共 {len(ks)} 条报警, 决定性 {int(dec.sum())} 条) ===")
    for name, Xm in [
        ('仅标量 (m_z, t, ent, c_t, cos0)', X_sc),
        ('Ridge: L20 (last+img+txt)',       X_l20),
        ('Ridge: L20 + 起点位移 + 标量',     X_rich),
    ]:
        oofs = ridge_cv_fast(Xm, y_dspl, folds, lams=(1e1, 1e2, 1e3, 1e4, 1e5), device=device)
        best_lam = max(oofs.keys(), key=lambda l: auroc(y_bin[dec], oofs[l][dec, 0]))
        sc = oofs[best_lam][:, 0]
        print(f"\n  [{name}] best_lam={best_lam:.0e} | 区分 救活vs误伤 AUROC={auroc(y_bin[dec], sc[dec]):.4f}")
        eval_oof_policy(all_keys, B, O, ks, sc)

    oof_mlp = mlp_cv_scores(X_rich, y_dspl, y_bin, folds, device=device)
    print(f"\n  [MLP (<1M): L20 + 起点位移 + 标量] 区分 救活vs误伤 AUROC={auroc(y_bin[dec], oof_mlp[dec]):.4f}")
    eval_oof_policy(all_keys, B, O, ks, oof_mlp)


if __name__ == '__main__':
    main()