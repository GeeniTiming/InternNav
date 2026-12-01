import numpy as np
import quaternion
import habitat
from habitat.utils.geometry_utils import quaternion_from_coeff
from habitat_baselines.config.default import get_config as get_habitat_config

import internnav.habitat_extensions.vln.measures  # noqa: F401


def rot_y(rad):
    return quaternion.from_rotation_vector(np.array([0.0, float(rad), 0.0]))


def main():
    cfg = get_habitat_config('scripts/eval/configs/vln_r2r.yaml')
    env = habitat.Env(cfg)
    obs = env.reset()
    # 先走几步非零位姿（左转2次、前进2步、右转1次）
    for a in [2, 2, 1, 1, 3]:
        obs = env.step(a)

    rgb_0 = obs['rgb'].astype(np.float32)
    pos = env.sim.get_agent_state().position
    yaw = float(obs['compass'][0])
    q0 = quaternion_from_coeff(env.current_episode.start_rotation)

    for sign, name in [(+1, '+yaw'), (-1, '-yaw')]:
        q_try = q0 * rot_y(sign * yaw)
        r = env.sim.get_observations_at(position=pos, rotation=q_try, keep_agent_at_new_pose=False)['rgb'].astype(np.float32)
        print(f"还原 0° ({name}): 像素 MAE = {np.abs(r - rgb_0).mean():.4f}")

    # 再真实向左转 6 步 (+90°)，验证左右转向正负号
    for _ in range(6):
        obs_l90 = env.step(2)
    rgb_l90 = obs_l90['rgb'].astype(np.float32)
    q_cur = env.sim.get_agent_state().rotation
    # 用未转前的 q_plus / q_minus 再叠加 ±90°
    q_base = q0 * rot_y(yaw)
    for deg in (+90, -90):
        q_try = q_base * rot_y(np.deg2rad(deg))
        r = env.sim.get_observations_at(position=pos, rotation=q_try, keep_agent_at_new_pose=False)['rgb'].astype(np.float32)
        print(f"相对 0° 旋转 {deg:+d}° 对比真实左转6步: 像素 MAE = {np.abs(r - rgb_l90).mean():.4f}")

    env.close()


if __name__ == '__main__':
    main()