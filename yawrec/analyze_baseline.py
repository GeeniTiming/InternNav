import glob
import json
import os
import sys

import numpy as np


def load_episodes(out_dir):
    seen = {}
    for fn in sorted(glob.glob(f'{out_dir}/yawlog/episodes_rank*.jsonl')):
        with open(fn) as f:
            for line in f:
                e = json.loads(line)
                seen[(e['scene_id'], int(e['episode_id']))] = e
    return list(seen.values())


def motion_steps(ep):
    """去掉低头步（act==5 不推进 step_id），避免连续步数重复计数。"""
    return [s for s in ep['steps_log'] if s['act'] != 5]


def first_sustained_dev(msteps, d_th, n_consec):
    """返回首次连续 n_consec 步满足 d_ref > d_th 的那个起始步的 step_id（t），未触发返回 None。"""
    run = 0
    for s in msteps:
        if s['d_ref'] > d_th:
            run += 1
            if run >= n_consec:
                return s['t']
        else:
            run = 0
    return None


def auroc(y_true, scores):
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=np.float64)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(s)
    s_sorted, y_sorted = s[order], y[order]
    n = len(s)
    ranks = np.arange(1, n + 1, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[i:j] = 0.5 * (i + 1 + j)
        i = j
    return float((ranks[y_sorted].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else './logs/yawrec/s2_baseline'
    eps = load_episodes(out_dir)
    n_tot = len(eps)
    n_zfeat = len(glob.glob(f'{out_dir}/zfeat/*.npz'))
    scenes = sorted({e['scene_id'] for e in eps})
    print(f"=== 概览: {n_tot} episodes | {len(scenes)} scenes | {n_zfeat} zfeat npz ===")

    succ_eps = [e for e in eps if e['success'] == 1.0]
    fail_eps = [e for e in eps if e['success'] != 1.0]
    print(f"成功: {len(succ_eps)} ({len(succ_eps)/n_tot:.1%}) | 失败: {len(fail_eps)} ({len(fail_eps)/n_tot:.1%})")
    print(f"OS=1 但 SR=0 (过冲/未停): {sum(1 for e in fail_eps if e['os']==1.0)} "
          f"(占总 {sum(1 for e in fail_eps if e['os']==1.0)/n_tot:.1%}, 占失败 {sum(1 for e in fail_eps if e['os']==1.0)/len(fail_eps):.1%})\n")

    # 1. 失败精细归因（基准偏航判据 d=2.0m, n=3 步）
    D_REF, N_REF = 2.0, 3
    buckets = {
        'overshoot_then_dev': 0,   # OS=1, SR=0 且偏航 >2m
        'overshoot_no_dev': 0,     # OS=1, SR=0 但未偏航 >2m（在目标附近没停/停在3m外）
        'offroute_dev': 0,         # OS=0 且偏航 >2m（主战场）
        'onroute_early_stop': 0,   # OS=0 未偏航，提前 STOP
        'onroute_timeout': 0,      # OS=0 未偏航，走满 500 步卡死
    }
    for e in fail_eps:
        ms = motion_steps(e)
        dev = first_sustained_dev(ms, D_REF, N_REF) is not None
        if e['os'] == 1.0:
            buckets['overshoot_then_dev' if dev else 'overshoot_no_dev'] += 1
        elif dev:
            buckets['offroute_dev'] += 1
        else:
            last_act = ms[-1]['act'] if ms else -1
            if e['steps'] >= 500 or last_act != 0:
                buckets['onroute_timeout'] += 1
            else:
                buckets['onroute_early_stop'] += 1

    print(f"=== 1. 失败归因拆分 (总失败={len(fail_eps)}, 偏航判据 d>{D_REF}m 且持续>={N_REF}步) ===")
    for k, v in buckets.items():
        print(f"  {k:22s}: {v:4d}  (占失败 {v/len(fail_eps):5.1%}, 占全体 {v/n_tot:5.1%})")
    print()

    # 2. 偏航判据 (d, n) 网格扫描 + 提前量（lead time）统计
    print("=== 2. 偏航判据 (d, n) 扫描 ===")
    hdr = (f"{'d(m)':>4} {'n':>2} | {'触发数':>5} {'触发率':>6} | "
           f"{'P(Fail|Dev)':>11} {'自救率':>6} {'失败覆盖':>8} | "
           f"{'剩余步中位':>9} {'剩余S2中位':>9} {'首次t中位':>8}")
    print(hdr)
    print("-" * len(hdr))
    lead_steps_for_plot, lead_s2_for_plot, first_t_for_plot = [], [], []
    for d_th in (1.5, 2.0, 2.5, 3.0):
        for n_consec in (1, 3, 5, 8):
            trig_fail, trig_succ = 0, 0
            rem_steps, rem_s2, first_ts = [], [], []
            for e in eps:
                ms = motion_steps(e)
                t_dev = first_sustained_dev(ms, d_th, n_consec)
                if t_dev is None:
                    continue
                if e['success'] == 1.0:
                    trig_succ += 1
                else:
                    trig_fail += 1
                    rem_steps.append(max(0, e['steps'] - t_dev))
                    # 统计 t_dev 之后的正常平视 S2 调用次数
                    s2_after = sum(
                        1 for s in e['steps_log']
                        if s.get('s2') and s.get('hist') is not None and s['t'] >= t_dev
                    )
                    rem_s2.append(s2_after)
                    first_ts.append(t_dev)
            tot_trig = trig_fail + trig_succ
            if tot_trig == 0:
                continue
            p_fail = trig_fail / tot_trig
            rec_rate = 1.0 - p_fail
            cov = trig_fail / len(fail_eps)
            med_rem = float(np.median(rem_steps)) if rem_steps else 0.0
            med_s2 = float(np.median(rem_s2)) if rem_s2 else 0.0
            med_t = float(np.median(first_ts)) if first_ts else 0.0
            print(f"{d_th:4.1f} {n_consec:2d} | {tot_trig:5d} {tot_trig/n_tot:6.1%} | "
                  f"{p_fail:11.1%} {rec_rate:6.1%} {cov:8.1%} | "
                  f"{med_rem:9.1f} {med_s2:9.1f} {med_t:8.1f}")
            if (d_th, n_consec) == (D_REF, N_REF):
                lead_steps_for_plot, lead_s2_for_plot, first_t_for_plot = rem_steps, rem_s2, first_ts
    print()

    # 3. 动作熵 (ent0, ent_m) 对“当前已偏航”和“最终失败”的区分度
    y_dev_step, y_fail_step, ent0_list, entm_list, hist_len_list = [], [], [], [], []
    for e in eps:
        failed = (e['success'] != 1.0)
        for s in e['steps_log']:
            if s.get('s2') and s.get('hist') is not None and 'ent0' in s:
                y_dev_step.append(s['d_ref'] > D_REF)
                y_fail_step.append(failed)
                ent0_list.append(s['ent0'])
                entm_list.append(s['ent_m'])
                hist_len_list.append(len(s['hist']))

    if ent0_list:
        y_dev_arr = np.array(y_dev_step)
        e0 = np.array(ent0_list)
        em = np.array(entm_list)
        print(f"=== 3. S2 正常决策步动作熵诊断力 (共 {len(e0)} 个 S2 步) ===")
        print(f"  区分【当前 d_ref>{D_REF}m】 AUROC: ent0={auroc(y_dev_arr, e0):.4f} | ent_m={auroc(y_dev_arr, em):.4f}")
        print(f"  区分【轨迹最终失败】   AUROC: ent0={auroc(y_fail_step, e0):.4f} | ent_m={auroc(y_fail_step, em):.4f}")
        print(f"  ent0 均值: 在轨={e0[~y_dev_arr].mean():.4f} vs 偏航={e0[y_dev_arr].mean():.4f}")
        print(f"  ent_m 均值: 在轨={em[~y_dev_arr].mean():.4f} vs 偏航={em[y_dev_arr].mean():.4f}")
        print()

    # 4. 历史帧步跨度（验证“视觉历史惯性”：偏航发生时历史有多老、占了多少帧）
    dev_step_ids, dev_hist_spans = [], []
    for e in fail_eps:
        ms = motion_steps(e)
        t_dev = first_sustained_dev(ms, D_REF, N_REF)
        if t_dev is None:
            continue
        for s in e['steps_log']:
            if s.get('s2') and s.get('hist') and s['t'] >= t_dev:
                dev_step_ids.append(s['t'])
                # 历史帧中早于 t_dev 的帧占比
                pre_ratio = np.mean([h < t_dev for h in s['hist']])
                dev_hist_spans.append(pre_ratio)
    if dev_hist_spans:
        print("=== 4. 偏航后 S2 历史帧结构（视觉历史惯性线索）===")
        print(f"  偏航后决策步中，历史帧来自偏航之前的平均占比: {np.mean(dev_hist_spans):.1%}")
        print(f"  (由于 linspace 均匀采样，起点第 0 帧始终被保留在历史中)\n")

    # 5. 画 3 张动机图（如果装了 matplotlib）
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        fig_dir = os.path.join(out_dir, 'figs')
        os.makedirs(fig_dir, exist_ok=True)

        # 图 1: 失败归因柱状图
        labels = ['Off-route\nDev', 'Overshoot\n+ Dev', 'Overshoot\n(No Dev)', 'On-route\nEarly Stop', 'On-route\nTimeout']
        vals = [
            buckets['offroute_dev'], buckets['overshoot_then_dev'],
            buckets['overshoot_no_dev'], buckets['onroute_early_stop'], buckets['onroute_timeout'],
        ]
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(labels, vals, color=['#d95f02', '#e7298a', '#7570b3', '#1b9e77', '#66a61e'])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 5, f"{v}\n({v/len(fail_eps):.1%})", ha='center', fontsize=9)
        ax.set_ylabel('Number of Failed Episodes')
        ax.set_title(f'Failure Attribution on R2R-CE val-unseen (N_fail={len(fail_eps)}, d>{D_REF}m, n>={N_REF})')
        ax.set_ylim(0, max(vals) * 1.2)
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig1_failure_attribution.png'), dpi=200)
        plt.close()

        # 图 2: 偏航阈值 vs 自救率 & 失败覆盖率
        ds = np.arange(0.5, 5.1, 0.5)
        rec_rates, fail_covs = [], []
        for d in ds:
            tf = sum(1 for e in fail_eps if first_sustained_dev(motion_steps(e), d, 3) is not None)
            ts = sum(1 for e in succ_eps if first_sustained_dev(motion_steps(e), d, 3) is not None)
            rec_rates.append(ts / max(tf + ts, 1) * 100)
            fail_covs.append(tf / len(fail_eps) * 100)
        fig, ax = plt.subplots(figsize=(6.5, 4))
        ax.plot(ds, rec_rates, 'o-', label='Self-Recovery Rate P(Succ | Dev)', linewidth=2)
        ax.plot(ds, fail_covs, 's--', label='Failure Coverage P(Dev | Fail)', linewidth=2)
        ax.set_xlabel('Sustained Deviation Threshold d_ref (m, n>=3 steps)')
        ax.set_ylabel('Percentage (%)')
        ax.set_title('Self-Recovery Rate Drops Sharply After Off-Route Deviation')
        ax.grid(alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig2_recovery_vs_threshold.png'), dpi=200)
        plt.close()

        # 图 3: 从首次偏航到最终失败的剩余步数分布（证明早检介入空间）
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
        ax1.hist(np.clip(lead_steps_for_plot, 0, 250), bins=25, color='#377eb8', edgecolor='white')
        ax1.axvline(np.median(lead_steps_for_plot), color='red', linestyle='--',
                    label=f'Median={np.median(lead_steps_for_plot):.0f} steps')
        ax1.set_xlabel('Remaining Steps After First Deviation (clipped at 250)')
        ax1.set_ylabel('Count')
        ax1.set_title('Intervention Window (Action Steps)')
        ax1.legend()

        ax2.hist(np.clip(lead_s2_for_plot, 0, 50), bins=25, color='#ff7f00', edgecolor='white')
        ax2.axvline(np.median(lead_s2_for_plot), color='red', linestyle='--',
                    label=f'Median={np.median(lead_s2_for_plot):.0f} S2 calls')
        ax2.set_xlabel('Remaining S2 Decisions After First Deviation (clipped at 50)')
        ax2.set_ylabel('Count')
        ax2.set_title('Intervention Window (S2 Decision Points)')
        ax2.legend()

        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, 'fig3_lead_time_window.png'), dpi=200)
        plt.close()
        print(f"已保存 3 张动机图到 {fig_dir}/")
    except Exception as ex:
        print(f"[跳过画图] {ex}")


if __name__ == '__main__':
    main()