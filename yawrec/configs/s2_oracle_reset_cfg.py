import os

from internnav.configs.agent import AgentCfg
from internnav.configs.evaluator import EnvCfg, EvalCfg

EXP = os.environ.get('YAW_EXP', 'reset_k0')
DEBUG_N = int(os.environ.get('YAW_DEBUG_N', 0)) or None

PRESETS = {
    'reset_k0':       dict(oracle_mode='reset',        oracle_keep_k=0, oracle_max_triggers=1),
    'reset_k2':       dict(oracle_mode='reset',        oracle_keep_k=2, oracle_max_triggers=1),
    'reset_k0_multi': dict(oracle_mode='reset',        oracle_keep_k=0, oracle_max_triggers=99, oracle_cooldown=15),
    'random_k0':      dict(oracle_mode='random_reset', oracle_keep_k=0, oracle_max_triggers=1),
}
assert EXP in PRESETS, f"Unknown YAW_EXP={EXP}, choose from {list(PRESETS)}"
OUT = f'./logs/yawrec/smoke_{EXP}' if DEBUG_N else f'./logs/yawrec/oracle_{EXP}'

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
        "port": "2333",
        "dist_url": "env://",
        "seed_per_episode": True,
        "save_zfeat": False,  # Oracle 验证不需要存特征，省时省盘
        "episode_filter_file": "yawrec/triggered_d2_n3.json",
        "debug_max_episodes": DEBUG_N,
        "oracle_d": 2.0,
        "oracle_n": 3,
        "oracle_interrupt": True,
        **PRESETS[EXP],
    },
)