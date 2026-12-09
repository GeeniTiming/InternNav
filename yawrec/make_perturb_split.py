import gzip
import json
import random

SEED = 2026
K_PER_SCENE = 25


def main():
    rng = random.Random(SEED)
    sp = json.load(open('yawrec/train_scene_split.json'))
    train_scs = set(sp['train_scenes'])
    holdout_scs = set(sp['select_scenes']) | set(sp['calib_scenes'])
    assert train_scs.isdisjoint(holdout_scs), 'Train 与 Select/Calib 场景必须严格互不相交！'

    used = {(sc, int(eid)) for sc, eid in sp['train_eps']}
    raw = json.load(gzip.open('data/vln_ce/raw_data/r2r/train/train.json.gz', 'rt'))['episodes']

    by_scene_fresh, by_scene_all = {}, {}
    for e in raw:
        sc = e['scene_id'].split('/')[-2]
        if sc not in train_scs:
            continue
        eid = int(e['episode_id'])
        by_scene_all.setdefault(sc, []).append(eid)
        if (sc, eid) not in used:
            by_scene_fresh.setdefault(sc, []).append(eid)

    picked = []
    n_fresh_tot = 0
    for sc in sorted(train_scs):
        fresh = sorted(by_scene_fresh.get(sc, []))
        if len(fresh) >= K_PER_SCENE:
            chosen = sorted(rng.sample(fresh, K_PER_SCENE))
            n_fresh_tot += len(chosen)
        else:
            chosen = list(fresh)
            n_fresh_tot += len(chosen)
            rem = [eid for eid in sorted(by_scene_all.get(sc, [])) if eid not in set(chosen)]
            need = min(K_PER_SCENE - len(chosen), len(rem))
            if need > 0:
                chosen.extend(rng.sample(rem, need))
            chosen.sort()
        picked.extend([[sc, int(eid)] for eid in chosen])

    out_path = 'yawrec/train_perturb_k25.json'
    json.dump(picked, open(out_path, 'w'))
    print(f'已生成 {out_path}: 共 {len(picked)} 条（严格来自 49 个 Train 场景，其中全新指令 {n_fresh_tot} 条）')


if __name__ == '__main__':
    main()