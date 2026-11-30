import os
import sys
import time

import numpy as np
import torch

from yawrec.analyze_baseline import auroc, load_episodes


def scene_folds(scenes, n_folds=5):
    counts = {}
    for sc in scenes:
        counts[sc] = counts.get(sc, 0) + 1
    ordered = sorted(counts.keys(), key=lambda s: -counts[s])
    sc2fold = {sc: i % n_folds for i, sc in enumerate(ordered)}
    return np.array([sc2fold[sc] for sc in scenes], dtype=np.int32)


@torch.no_grad()
def ridge_cv_fast(X_np, Y_np, folds, lams=(1e1, 1e2, 1e3, 1e4, 1e5), device='cuda'):
    """每折只做 1 次特征分解，同时算完所有 lam 与多列目标 Y；当 N<D 时自动切对偶核矩阵。"""
    if Y_np.ndim == 1:
        Y_np = Y_np[:, None]
    N, D = X_np.shape
    K = Y_np.shape[1]
    oofs = {lam: np.zeros((N, K), dtype=np.float64) for lam in lams}

    for f in np.unique(folds):
        tr = folds != f
        va = ~tr
        Xtr = torch.as_tensor(X_np[tr], dtype=torch.float32, device=device)
        Xva = torch.as_tensor(X_np[va], dtype=torch.float32, device=device)
        Ytr = torch.as_tensor(Y_np[tr], dtype=torch.float32, device=device)

        mu = Xtr.mean(0, keepdim=True)
        sd = Xtr.std(0, keepdim=True).clamp_min(1e-5)
        Xtr = (Xtr - mu) / sd
        Xva = (Xva - mu) / sd
        y_mean = Ytr.mean(0, keepdim=True)
        Yc = Ytr - y_mean

        if Xtr.shape[0] < D:  # 对偶解法 (N_tr x N_tr)
            G = Xtr @ Xtr.T
            eigvals, Q = torch.linalg.eigh(G)
            eigvals = eigvals.clamp_min(0.0).unsqueeze(1)
            QtY = Q.T @ Yc
            Kva = Xva @ Xtr.T
            for lam in lams:
                alpha = Q @ (QtY / (eigvals + lam))
                oofs[lam][va] = (Kva @ alpha + y_mean).cpu().numpy()
        else:  # 原问题解法 (D x D)
            G = Xtr.T @ Xtr
            eigvals, Q = torch.linalg.eigh(G)
            eigvals = eigvals.clamp_min(0.0).unsqueeze(1)
            QtXty = Q.T @ (Xtr.T @ Yc)
            for lam in lams:
                W = Q @ (QtXty / (eigvals + lam))
                oofs[lam][va] = (Xva @ W + y_mean).cpu().numpy()
        del Xtr, Xva, Ytr, G, eigvals, Q
    return oofs


def best_oof(oofs, y_true, col=0, mask=None):
    m = slice(None) if mask is None else mask
    best = (-1.0, None, None)
    for lam, arr in oofs.items():
        sc = arr[:, col]
        auc = auroc(y_true[m], sc[m])
        if auc > best[0]:
            best = (auc, lam, sc)
    return best


def main():
    t0 = time.time()
    base_dir = sys.argv[1] if len(sys.argv) > 1 else './logs/yawrec/s2_baseline'
    ora_dir = sys.argv[2] if len(sys.argv) > 2 else './logs/yawrec/oracle_reset_k0'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"[probe] 使用设备: {device} | 正在加载日志与 zfeat...", flush=True)

    eps = load_episodes(base_dir)
    keys_feat = [f'L{l}_{k}' for l in (13, 20, 27) for k in ('last', 'img', 'txt')]
    feats = {k: [] for k in keys_feat}
    dz_l20_last = []
    meta_scene, meta_ep, meta_t, meta_dref, meta_fail, meta_ent0, meta_entm = [], [], [], [], [], [], []
    ep_step_feats = {}

    for ei, e in enumerate(eps):
        sc, eid = e['scene_id'], int(e['episode_id'])
        zp = os.path.join(base_dir, 'zfeat', f'{sc}_{eid:04d}.npz')
        if not os.path.exists(zp):
            continue
        s2_map = {int(s['t']): s for s in e['steps_log'] if s.get('s2') and s.get('hist') is not None}
        with np.load(zp) as z:
            zt = z['t']
            zld = z['lookdown']
            valid = [i for i in range(len(zt)) if (not bool(zld[i])) and (int(zt[i]) in s2_map)]
            if not valid:
                continue
            for k in keys_feat:
                arr = z[k][valid].astype(np.float32)  # 每个 key 只解压 1 次！
                feats[k].append(arr)
                if k == 'L20_last':
                    dz = np.zeros_like(arr)
                    if len(arr) > 1:
                        dz[1:] = arr[1:] - arr[:-1]
                    dz_l20_last.append(dz)
        base_row = len(meta_t)
        ep_rows = {}
        for j, i in enumerate(valid):
            t = int(zt[i])
            s = s2_map[t]
            meta_scene.append(sc)
            meta_ep.append((sc, eid))
            meta_t.append(t)
            meta_dref.append(float(s['d_ref']))
            meta_fail.append(int(e['success'] != 1.0))
            meta_ent0.append(float(s.get('ent0', 0.0)))
            meta_entm.append(float(s.get('ent_m', 0.0)))
            ep_rows[t] = base_row + j
        ep_step_feats[(sc, eid)] = ep_rows
        if (ei + 1) % 300 == 0 or (ei + 1) == len(eps):
            print(f"[probe] 加载进度 {ei+1}/{len(eps)} ({time.time()-t0:.1f}s)", flush=True)

    for k in keys_feat:
        feats[k] = np.concatenate(feats[k], axis=0)
    dz_l20_last = np.concatenate(dz_l20_last, axis=0)
    n = len(meta_t)
    print(f"[probe] 加载完成: {n} 个 S2 步, 耗时 {time.time()-t0:.1f}s\n", flush=True)

    folds = scene_folds(meta_scene, n_folds=5)
    y_dev = (np.array(meta_dref) > 2.0).astype(np.float32)
    y_fail = np.array(meta_fail, dtype=np.float32)
    y_dev_fail = ((np.array(meta_dref) > 2.0) & (y_fail > 0.5)).astype(np.float32)
    Y2 = np.stack([y_dev, y_dev_fail], axis=1)
    aux = np.stack([np.array(meta_t) / 100.0, np.array(meta_ent0), np.array(meta_entm)], axis=1).astype(np.float32)

    print(f"=== Part 1: D_traj 留场景 5 折交叉验证 (11 场景零泄漏) ===")
    print(f"  正样本占比: 当前偏航(d>2m)={y_dev.mean():.1%} | 结果感知偏航(d>2m & Fail)={y_dev_fail.mean():.1%}")
    print(f"  [对比基线] 动作熵 ent0 AUROC: 当前偏航={auroc(y_dev, meta_ent0):.4f} | 结果感知偏航={auroc(y_dev_fail, meta_ent0):.4f}")
    print(f"  [对比基线] 仅步数 t   AUROC: 当前偏航={auroc(y_dev, meta_t):.4f} | 结果感知偏航={auroc(y_dev_fail, meta_t):.4f}\n", flush=True)

    print(f"{'特征':18s} | {'当前偏航 AUROC':>14s} | {'结果感知偏航 AUROC':>18s} | {'最优 lam':>8s}", flush=True)
    print("-" * 68, flush=True)
    lams = (1e1, 1e2, 1e3, 1e4, 1e5)
    for k in keys_feat:
        X = feats[k]
        oofs = ridge_cv_fast(X, Y2, folds, lams=lams, device=device)
        auc_dev, _, _ = best_oof(oofs, y_dev, col=0)
        auc_df, lam_df, _ = best_oof(oofs, y_dev_fail, col=1)
        print(f"{k:18s} | {auc_dev:14.4f} | {auc_df:18.4f} | {lam_df:8.0e}", flush=True)

    # 组合特征：先拼 L20_last + L27_last + aux (7171 维) 和 + Δz (10755 维)
    for cname, Xc in [
        ('L20+L27+aux', np.concatenate([feats['L20_last'], feats['L27_last'], aux], axis=1)),
        ('L20+L27+Δz+aux', np.concatenate([feats['L20_last'], feats['L27_last'], dz_l20_last, aux], axis=1)),
    ]:
        oofs = ridge_cv_fast(Xc, Y2, folds, lams=lams, device=device)
        auc_dev, _, _ = best_oof(oofs, y_dev, col=0)
        auc_df, lam_df, oof_df_c = best_oof(oofs, y_dev_fail, col=1)
        print(f"{cname:18s} | {auc_dev:14.4f} | {auc_df:18.4f} | {lam_df:8.0e}", flush=True)

    # Episode 级 EMA 平滑（alpha=0.5）
    ep_max_score, ep_y_fail, ema_by_ep = {}, {}, {}
    for idx, epk in enumerate(meta_ep):
        sc_val = oof_df_c[idx]
        cur = 0.5 * sc_val + 0.5 * ema_by_ep.get(epk, sc_val)
        ema_by_ep[epk] = cur
        ep_max_score[epk] = max(ep_max_score.get(epk, -1e9), cur)
        ep_y_fail[epk] = meta_fail[idx]
    ekeys = sorted(ep_max_score)
    print(f"\n  [Episode 级] EMA 峰值预测最终失败 AUROC = "
          f"{auroc([ep_y_fail[k] for k in ekeys], [ep_max_score[k] for k in ekeys]):.4f}\n", flush=True)

    # ---------- Part 2: G_mem 反事实门控初探 (KEEP vs RESET) ----------
    if not os.path.exists(ora_dir):
        return
    base_map = {(e['scene_id'], int(e['episode_id'])): e for e in eps}
    ora_map = {(e['scene_id'], int(e['episode_id'])): e for e in load_episodes(ora_dir)}
    paired = sorted(set(base_map) & set(ora_map))

    g_X_z, g_X_aux, g_y_bin, g_y_dspl, g_scenes, g_keys = [], [], [], [], [], []
    for k in paired:
        b, o = base_map[k], ora_map[k]
        s_int = next((x for x in o['steps_log'] if x.get('interv')), None)
        if s_int is None or k not in ep_step_feats or not ep_step_feats[k]:
            continue
        t_int = int(s_int['t'])
        avail = [t for t in ep_step_feats[k] if t <= t_int]
        t_pick = max(avail) if avail else min(ep_step_feats[k])
        row = ep_step_feats[k][t_pick]

        g_X_z.append(np.concatenate([feats['L20_last'][row], feats['L27_last'][row]]))
        g_X_aux.append([t_int / 100.0, meta_ent0[row], meta_entm[row]])
        bs, os_ = int(b['success'] == 1.0), int(o['success'] == 1.0)
        g_y_bin.append(1 if (bs == 0 and os_ == 1) else (0 if (bs == 1 and os_ == 0) else -1))
        g_y_dspl.append(float(o['spl'] - b['spl']))
        g_scenes.append(k[0])
        g_keys.append(k)

    g_X_z = np.stack(g_X_z)
    g_X_aux = np.asarray(g_X_aux, dtype=np.float32)
    g_y_bin = np.asarray(g_y_bin)
    g_y_dspl = np.asarray(g_y_dspl, dtype=np.float32)
    g_folds = scene_folds(g_scenes, n_folds=5)
    decisive = g_y_bin >= 0

    print(f"=== Part 2: G_mem 留场景 5 折初探 (615 对样本, 决定性样本={int(decisive.sum())} 条) ===")
    print(f"  仅凭触发步数 (-t)  区分 救活 vs 误伤 AUROC = {auroc(g_y_bin[decisive], -g_X_aux[decisive, 0]):.4f}", flush=True)
    for name, Xg in [('仅 z_t (L20+L27)', g_X_z), ('z_t + (t, ent)', np.concatenate([g_X_z, g_X_aux], axis=1))]:
        oofs = ridge_cv_fast(Xg, g_y_dspl, g_folds, lams=(1e2, 1e3, 1e4, 1e5), device=device)
        auc, lam, oof = best_oof(oofs, g_y_bin, col=0, mask=decisive)
        all_keys = sorted(base_map)
        pick_map = {k: (ora_map[k] if oof[i] > 0 else base_map[k]) for i, k in enumerate(g_keys)}
        sr = np.mean([(pick_map.get(k, base_map[k]))['success'] for k in all_keys])
        spl = np.mean([(pick_map.get(k, base_map[k]))['spl'] for k in all_keys])
        print(f"  {name:18s} AUROC={auc:.4f} (lam={lam:.0e}) | "
              f"OOF 选 RESET 占比={np.mean(oof > 0):.1%} -> 全量 SR={sr:.4f} SPL={spl:.4f}", flush=True)

    print(f"\n[probe] 全部完成，总耗时 {time.time()-t0:.1f}s", flush=True)


if __name__ == '__main__':
    main()