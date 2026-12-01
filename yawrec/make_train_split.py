import gzip
import json
import random

DATA = 'data/vln_ce/raw_data/r2r/train/train.json.gz'
K_PER_SCENE = 40  # 每场景最多抽 40 条，覆盖全部 61 场景，总计约 2300–2440 条
SEED = 42


def main():
    rng = random.Random(SEED)
    raw = json.load(gzip.open(DATA))['episodes']

    by_scene = {}
    for e in raw:
        sc = e['scene_id'].split('/')[-2]
        by_scene.setdefault(sc, []).append(int(e['episode_id']))

    # 按场景体量排序后分层抽样，保证 Train(49) / Calib(6) / Select(6) 场景大小均衡且严格互不相交
    ordered = sorted(by_scene.keys(), key=lambda s: (-len(by_scene[s]), s))
    calib_scenes, select_scenes, train_scenes = [], [], []
    strata = [ordered[i::6] for i in range(6)]
    for st in strata:
        st = list(st)
        rng.shuffle(st)
        calib_scenes.append(st[0])
        select_scenes.append(st[1])
        train_scenes.extend(st[2:])

    train_scenes.sort()
    calib_scenes.sort()
    select_scenes.sort()

    def sample_eps(scenes):
        out = []
        for sc in scenes:
            eids = sorted(by_scene[sc])
            if len(eids) > K_PER_SCENE:
                eids = sorted(rng.sample(eids, K_PER_SCENE))
            out.extend([[sc, eid] for eid in eids])
        return out

    split = {
        'seed': SEED,
        'k_per_scene': K_PER_SCENE,
        'train_scenes': train_scenes,
        'calib_scenes': calib_scenes,
        'select_scenes': select_scenes,
        'train_eps': sample_eps(train_scenes),
        'calib_eps': sample_eps(calib_scenes),
        'select_eps': sample_eps(select_scenes),
    }
    json.dump(split, open('yawrec/train_scene_split.json', 'w'), indent=2)

    all_collect = split['train_eps'] + split['calib_eps'] + split['select_eps']
    json.dump(all_collect, open('yawrec/train_collect_k40.json', 'w'))

    print(f"场景切分: Train={len(train_scenes)} | Calib={len(calib_scenes)} | Select={len(select_scenes)}")
    print(f"抽样条数: Train={len(split['train_eps'])} | Calib={len(split['calib_eps'])} | "
          f"Select={len(split['select_eps'])} | 总计={len(all_collect)}")


if __name__ == '__main__':
    main()