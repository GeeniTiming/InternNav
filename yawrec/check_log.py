import glob
import json
import sys

import numpy as np

out = sys.argv[1]
eps = []
for fn in glob.glob(f'{out}/yawlog/episodes_rank*.jsonl'):
    eps += [json.loads(l) for l in open(fn)]
print(f"episodes: {len(eps)}")
if not eps:
    sys.exit()
sr = np.mean([e['success'] for e in eps])
spl = np.mean([e['spl'] for e in eps])
print(f"SR={sr:.3f}  SPL={spl:.3f}")
n_s2 = [sum(1 for s in e['steps_log'] if s.get('s2')) for e in eps]
max_dref = [max(s['d_ref'] for s in e['steps_log']) for e in eps if e['steps_log']]
print(f"平均步数={np.mean([e['steps'] for e in eps]):.1f}  平均S2调用={np.mean(n_s2):.1f}")
for th in (1, 2, 3, 5):
    fail = [m for e, m in zip(eps, max_dref) if not e['success']]
    succ = [m for e, m in zip(eps, max_dref) if e['success']]
    print(f"max d_ref>{th}m  失败中占比={np.mean(np.array(fail) > th):.2f}  成功中占比={np.mean(np.array(succ) > th):.2f}")
e = eps[0]
print("示例 step:", json.dumps(e['steps_log'][0], ensure_ascii=False)[:300])
zs = glob.glob(f'{out}/zfeat/*.npz')
if zs:
    z = np.load(zs[0])
    print("zfeat keys:", {k: z[k].shape for k in z.files})