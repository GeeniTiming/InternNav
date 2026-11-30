import sys

import numpy as np

from yawrec.analyze_baseline import load_episodes


def main():
    base_dir = sys.argv[1]
    ora_dir = sys.argv[2]
    base_map = {(e['scene_id'], int(e['episode_id'])): e for e in load_episodes(base_dir)}
    ora_map = {(e['scene_id'], int(e['episode_id'])): e for e in load_episodes(ora_dir)}

    keys = sorted(set(base_map) & set(ora_map))
    print(f"=== 配对对比: {ora_dir} vs {base_dir} ===")
    print(f"基线总数={len(base_map)} | 配对重跑数={len(keys)}")
    if not keys:
        return

    f2s, s2f, f2f, s2s = [], [], [], []
    trig_cnt = 0
    spl_diffs = []
    for k in keys:
        b, o = base_map[k], ora_map[k]
        bs, os_ = int(b['success'] == 1.0), int(o['success'] == 1.0)
        if any(s.get('interv') for s in o['steps_log']):
            trig_cnt += 1
        spl_diffs.append(o['spl'] - b['spl'])
        if bs == 0 and os_ == 1:
            f2s.append(k)
        elif bs == 1 and os_ == 0:
            s2f.append(k)
        elif bs == 0 and os_ == 0:
            f2f.append(k)
        else:
            s2s.append(k)

    print(f"实际触发介入: {trig_cnt}/{len(keys)} ({trig_cnt/len(keys):.1%})")
    print(f"\n--- 2x2 反事实配对矩阵 (KEEP=基线 vs RESET=介入) ---")
    print(f"  Fail -> Succ (救活, ΔR>0): {len(f2s):4d}  (占原失败 {len(f2s)/max(len(f2s)+len(f2f),1):.1%})")
    print(f"  Succ -> Fail (误伤, ΔR<0): {len(s2f):4d}  (占原成功 {len(s2f)/max(len(s2f)+len(s2s),1):.1%})")
    print(f"  Fail -> Fail (未救活)    : {len(f2f):4d}")
    print(f"  Succ -> Succ (保持成功)  : {len(s2s):4d}")
    print(f"  净增成功数               : {len(f2s) - len(s2f):+d}")

    # 细分救活来源：过冲 vs 纯走偏
    f2s_os = sum(1 for k in f2s if base_map[k]['os'] == 1.0)
    print(f"  救活来源拆分: 纯偏航(OS=0)={len(f2s)-f2s_os} 条 | 过冲偏航(OS=1)={f2s_os} 条")

    # 配对子集指标
    b_sr = np.mean([base_map[k]['success'] for k in keys])
    o_sr = np.mean([ora_map[k]['success'] for k in keys])
    b_spl = np.mean([base_map[k]['spl'] for k in keys])
    o_spl = np.mean([ora_map[k]['spl'] for k in keys])
    print(f"\n--- 615 条触发子集指标 ---")
    print(f"  Baseline (KEEP) : SR={b_sr:.3f}  SPL={b_spl:.3f}")
    print(f"  Oracle   (RESET): SR={o_sr:.3f} ({o_sr-b_sr:+.3f})  SPL={o_spl:.3f} ({o_spl-b_spl:+.3f})")

    # 折算到全量 1839 条（未触发的 1224 条取基线）
    all_keys = sorted(base_map)
    full_b_sr = np.mean([base_map[k]['success'] for k in all_keys])
    full_b_spl = np.mean([base_map[k]['spl'] for k in all_keys])
    full_o_sr = np.mean([(ora_map[k] if k in ora_map else base_map[k])['success'] for k in all_keys])
    full_o_spl = np.mean([(ora_map[k] if k in ora_map else base_map[k])['spl'] for k in all_keys])

    # Oracle G_mem 上界：每条取 KEEP 与 RESET 中 SPL 更高者（优先成功）
    best_sr, best_spl = [], []
    for k in all_keys:
        b = base_map[k]
        o = ora_map.get(k, b)
        pick = o if (o['success'], o['spl']) > (b['success'], b['spl']) else b
        best_sr.append(pick['success'])
        best_spl.append(pick['spl'])

    print(f"\n--- 折算全量 {len(all_keys)} 条 R2R-CE val-unseen ---")
    print(f"  Baseline (Always KEEP)       : SR={full_b_sr:.4f}  SPL={full_b_spl:.4f}")
    print(f"  Oracle Det + Always RESET    : SR={full_o_sr:.4f} ({full_o_sr-full_b_sr:+.4f})  SPL={full_o_spl:.4f} ({full_o_spl-full_b_spl:+.4f})")
    print(f"  Oracle Det + Oracle G_mem    : SR={np.mean(best_sr):.4f} ({np.mean(best_sr)-full_b_sr:+.4f})  SPL={np.mean(best_spl):.4f} ({np.mean(best_spl)-full_b_spl:+.4f})")
    print(f"  (ΔSPL>0.01 占比={np.mean(np.array(spl_diffs)>0.01):.1%}, ΔSPL<-0.01 占比={np.mean(np.array(spl_diffs)<-0.01):.1%})")


if __name__ == '__main__':
    main()