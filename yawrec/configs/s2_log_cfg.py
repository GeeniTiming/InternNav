import os

from internnav.configs.agent import AgentCfg
from internnav.configs.evaluator import EnvCfg, EvalCfg

DEBUG_N = int(os.environ.get('YAW_DEBUG_N', 0)) or None   # 冒烟测试用：每个 rank 只跑 N 条
OUT = './logs/yawrec/s2_smoke' if DEBUG_N else './logs/yawrec/s2_baseline'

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
        # ---- yawrec 新增 ----
        "seed_per_episode": True,       # 设为 False 可与官方逐条完全一致
        "save_zfeat": True,
        "zfeat_layers": [-15, -8, -1],  # 中层 / 中高层 / 最后一层
        "debug_max_episodes": DEBUG_N,
    },
)