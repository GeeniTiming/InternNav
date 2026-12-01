import os

from internnav.configs.agent import AgentCfg
from internnav.configs.evaluator import EnvCfg, EvalCfg

DEBUG_N = int(os.environ.get('YAW_DEBUG_N', 0)) or None
OUT = './logs/yawrec/train_smoke' if DEBUG_N else './logs/yawrec/s2_train_k40'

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
        "max_steps_per_episode": 500,
        "port": "2334",
        "dist_url": "env://",
        "seed_per_episode": True,
        "save_zfeat": True,
        "zfeat_layers": [-8],  # 只存最优中高层 L20 (last/img/txt)，总占用约 1 GB
        "episode_filter_file": "yawrec/train_collect_k40.json",
        "debug_max_episodes": DEBUG_N,
        "oracle_mode": "none",
    },
)