import os

from internnav.configs.agent import AgentCfg
from internnav.configs.evaluator import EnvCfg, EvalCfg

DEBUG_N = int(os.environ.get('YAW_DEBUG_N', 0)) or None
OUT = './logs/yawrec/smoke_train_perturb' if DEBUG_N else './logs/yawrec/s2_train_perturb'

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
    env=EnvCfg(env_type='habitat', env_settings={'config_path': 'yawrec/configs/vln_r2r_train.yaml'}),
    eval_type='habitat_vln_yawlog',
    eval_settings={
        "output_path": OUT,
        "save_video": False,
        "epoch": 0,
        "max_steps_per_episode": 160,  # 覆盖全部早中程偏航与自救窗口，提速 2.5 倍
        "port": "2336",
        "dist_url": "env://",
        "seed_per_episode": True,
        "save_zfeat": True,
        "zfeat_layers": [-8],          # L20，同时保留每步 pos/yaw 供后续 LoRA 渲染多视角/历史帧
        "episode_filter_file": "yawrec/train_perturb_k25.json",
        "debug_max_episodes": DEBUG_N,
        "oracle_mode": "none",
        "perturb_mode": "early_branch",
    },
)