import os

from internnav.configs.agent import AgentCfg
from internnav.configs.evaluator import EnvCfg, EvalCfg

EXP = os.environ.get('YAW_EXP', 'calib95_w2')
DEBUG_N = int(os.environ.get('YAW_DEBUG_N', 0)) or None

PRESETS = {
    'calib95_w2': dict(dtraj_tau=0.803, dtraj_consec=2, dtraj_max_triggers=1),  # 纯 Calib P95 共形阈值，零偷看
    'tau85_w1':   dict(dtraj_tau=0.850, dtraj_consec=1, dtraj_max_triggers=1),
    'tau88_w1':   dict(dtraj_tau=0.880, dtraj_consec=1, dtraj_max_triggers=1),
}
assert EXP in PRESETS, f"Unknown YAW_EXP={EXP}"
OUT = f'./logs/yawrec/smoke_online_{EXP}' if DEBUG_N else f'./logs/yawrec/online_dtraj_{EXP}'

eval_cfg = EvalCfg(
    agent=AgentCfg(
        model_name='internvla_n1',
        model_settings={
            "mode": "system2",
            "model_path": "checkpoints/InternVLA-N1-System2",
            "num_history": 8,
            "resize_w": 384,
            "resize_h": 384,
            "max_new_tokens": 1024,
            "vis_debug": False,
        },
    ),
    env=EnvCfg(env_type='habitat', env_settings={'config_path': 'scripts/eval/configs/vln_r2r.yaml'}),
    eval_type='habitat_vln_yawlog',
    eval_settings={
        "output_path": OUT,
        "save_video": False,
        "epoch": 0,
        "max_steps_per_episode": 500,
        "port": "2335",
        "dist_url": "env://",
        "seed_per_episode": True,
        "save_zfeat": False,
        "episode_filter_file": "yawrec/online_dtraj_cand72.json",
        "debug_max_episodes": DEBUG_N,
        "oracle_mode": "none",
        "dtraj_ckpt": "./logs/yawrec/dtraj_ydf.pt",
        "dtraj_cooldown": 15,
        **PRESETS[EXP],
    },
)