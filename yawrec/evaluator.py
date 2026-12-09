import copy
import json
import os
import random
import re

import numpy as np
import quaternion
import torch
import tqdm
from depth_camera_filtering import filter_depth
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from PIL import Image

from internnav.evaluator import Evaluator  # 导入时会注册官方 habitat_vln
import internnav.habitat_extensions.vln.habitat_vln_evaluator as hve
import habitat_sim

from yawrec.geometry import polyline_distance
from yawrec.hooks import LayerTap
from yawrec.train_dtraj import DTrajNet

# 官方 register 装饰器没有 return，模块里的类名是 None，只能从注册表取
BaseEval = Evaluator.evaluators['habitat_vln']
A = hve.action_code


class YawLogEvaluator(BaseEval):
    def __init__(self, cfg):
        super().__init__(cfg)
        s = cfg.eval_settings
        assert self.model_args.mode == 'system2', "第一轮只支持 system2 模式"

        self.seed_per_episode = s.get('seed_per_episode', True)
        self.perturb_mode = s.get('perturb_mode', 'none')
        self.save_zfeat = s.get('save_zfeat', True)

        self.oracle_mode = s.get('oracle_mode', 'none')          # 'none' | 'reset' | 'random_reset'
        self.oracle_d = float(s.get('oracle_d', 2.0))
        self.oracle_n = int(s.get('oracle_n', 3))
        self.oracle_keep_k = int(s.get('oracle_keep_k', 0))      # 0=全清, >0=保留最近k帧
        self.oracle_max_triggers = int(s.get('oracle_max_triggers', 1))
        self.oracle_cooldown = int(s.get('oracle_cooldown', 15))
        self.oracle_interrupt = bool(s.get('oracle_interrupt', True))

        filt = s.get('episode_filter_file')
        if filt:
            allowed = {(x[0], int(x[1])) for x in json.load(open(filt))}
            self.env.episodes = [
                ep for ep in self.env.episodes
                if (ep.scene_id.split('/')[-2], int(ep.episode_id)) in allowed
            ]
            print(f"[yawrec] 过滤名单后 rank {self.rank} 跑 {len(self.env.episodes)} 条", flush=True)

        n = s.get('debug_max_episodes')
        if n:
            self.env.episodes = self.env.episodes[: int(n)]
            print(f"[yawrec] 调试模式：rank {self.rank} 只跑 {len(self.env.episodes)} 条", flush=True)

        self.log_dir = os.path.join(self.output_path, 'yawlog')
        self.zfeat_dir = os.path.join(self.output_path, 'zfeat')
        os.makedirs(self.log_dir, exist_ok=True)
        os.makedirs(self.zfeat_dir, exist_ok=True)

        self.tap = LayerTap(self.model, s.get('zfeat_layers', [-15, -8, -1])) if self.save_zfeat else None
        self.dtraj_net = None
        dtraj_ckpt = s.get('dtraj_ckpt')
        if dtraj_ckpt:
            if self.tap is None:
                self.tap = LayerTap(self.model, [-8])
            ck = torch.load(dtraj_ckpt, map_location='cpu', weights_only=False)
            self.dtraj_net = DTrajNet(ck['in_dim'], hidden=ck['hidden']).to(self.device)
            self.dtraj_net.load_state_dict(ck['state_dict'])
            self.dtraj_net.eval()
            self.dtraj_spec = ck['spec']
            self.dtraj_mu = torch.as_tensor(ck['mu'], dtype=torch.float32, device=self.device)
            self.dtraj_sd = torch.as_tensor(ck['sd'], dtype=torch.float32, device=self.device)
            self.dtraj_alpha = float(s.get('dtraj_alpha', ck.get('alpha_ema', 0.5)))
            self.dtraj_time_norm = s.get('dtraj_time_norm')  # None 或 (a, b, sd)
            self.dtraj_min_t = int(s.get('dtraj_min_t', 0))
            self.dtraj_max_t = int(s.get('dtraj_max_t', 9999))
            self.dtraj_tau = float(s.get('dtraj_tau', 0.803))
            self.dtraj_consec = int(s.get('dtraj_consec', 2))
            self.dtraj_max_triggers = int(s.get('dtraj_max_triggers', 1))
            self.dtraj_cooldown = int(s.get('dtraj_cooldown', 15))
            print(f"[yawrec] 挂载在线 D_traj: {dtraj_ckpt} | spec={self.dtraj_spec} | "
                  f"tau={self.dtraj_tau} W={self.dtraj_consec}", flush=True)
        self.image_token_id = getattr(self.model.config, 'image_token_id', None)
        if self.image_token_id is None:
            self.image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")

    # ---------------- 工具函数 ----------------
    def _select_history(self, step_id, hist_start):
        """hist_start=0 时与官方完全一致；>0 时只在 [hist_start, step_id-1] 内均匀采样。"""
        if step_id == 0:
            return []
        lo = min(hist_start, step_id)
        if lo > step_id - 1:
            return []
        return sorted(np.unique(np.linspace(lo, step_id - 1, self.num_history, dtype=np.int32)).tolist())

    def _sample_decoy_goal(self, sim, cur_pos, ref_path, goal_pos, target_dref, rng_p):
        """在当前楼层 NavMesh 上找一个真正可走通、且不抄近道靠近真终点的错房间/岔路诱饵点。"""
        pf = sim.pathfinder
        sp = habitat_sim.ShortestPath()
        sp.requested_start = np.asarray(cur_pos, dtype=np.float32)
        sp.requested_end = np.asarray(goal_pos, dtype=np.float32)
        d_cur_goal = float(sp.geodesic_distance) if pf.find_path(sp) else 999.0

        has_near = hasattr(pf, 'get_random_navigable_point_near')
        for td in (target_dref, max(1.6, target_dref - 0.8)):
            best_q, best_sc = None, -1e9
            for _ in range(120):
                q = pf.get_random_navigable_point_near(cur_pos, 6.5) if has_near else pf.get_random_navigable_point()
                q = np.asarray(q, dtype=np.float64)
                if not np.isfinite(q).all() or abs(q[1] - cur_pos[1]) > 1.0:
                    continue
                d_ref_q, _, _ = polyline_distance(q, ref_path)
                if d_ref_q < td:
                    continue
                sp.requested_start = np.asarray(cur_pos, dtype=np.float32)
                sp.requested_end = q.astype(np.float32)
                if not pf.find_path(sp) or not np.isfinite(sp.geodesic_distance):
                    continue
                d_walk = float(sp.geodesic_distance)
                if d_walk < 2.0 or d_walk > 7.0:
                    continue
                sp.requested_start = q.astype(np.float32)
                sp.requested_end = np.asarray(goal_pos, dtype=np.float32)
                d_q_goal = float(sp.geodesic_distance) if pf.find_path(sp) else d_cur_goal
                if d_q_goal < d_cur_goal - 0.5:
                    continue
                sc = -abs(d_ref_q - (td + 0.6)) - 0.25 * abs(d_walk - 3.8) + rng_p.uniform(-0.3, 0.3)
                if sc > best_sc:
                    best_sc, best_q = sc, q
            if best_q is not None:
                return best_q
        return None

    def _record(self, observations, step_id, action, ref_path, hist_start, s2_info):
        st = self.env._env.sim.get_agent_state()
        info = self.env.get_metrics()
        pos = np.asarray(st.position, dtype=np.float64)
        d_ref, prog, _ = polyline_distance(pos, ref_path)
        coll = info.get('collisions') or {}
        rec = {
            't': int(step_id),
            'act': int(action),
            'pos': [round(float(v), 3) for v in pos],
            'yaw': round(float(observations['compass'][0]), 4),
            'dtg': round(float(info['distance_to_goal']), 3),
            'd_ref': round(d_ref, 3),
            'prog': round(prog, 3),
            'coll': bool(coll.get('is_collision', False)),
            'hs': int(hist_start),
        }
        if s2_info:
            rec.update(s2_info)
        return rec

    @torch.no_grad()
    def _score_dtraj(self, feats, prev_feats, step_id):
        v_last = feats['L20_last'].astype(np.float32)
        v_img = feats['L20_img'].astype(np.float32)
        v_txt = feats['L20_txt'].astype(np.float32)
        if self.dtraj_spec == 'L20_img':
            vec = v_img
        elif self.dtraj_spec == 'L20_all':
            vec = np.concatenate([v_last, v_img, v_txt])
        elif self.dtraj_spec == 'L20_all+dz':
            dz_last = np.zeros_like(v_last) if prev_feats is None else (v_last - prev_feats[0])
            dz_txt = np.zeros_like(v_txt) if prev_feats is None else (v_txt - prev_feats[1])
            vec = np.concatenate([v_last, v_img, v_txt, dz_last, dz_txt])
        else:
            raise ValueError(f"Unsupported dtraj_spec: {self.dtraj_spec}")
        x = torch.as_tensor(vec, dtype=torch.float32, device=self.device).unsqueeze(0)
        x = (x - self.dtraj_mu) / self.dtraj_sd
        logit = float(self.dtraj_net(x).item())
        if self.dtraj_time_norm is not None:
            a, b, sd = self.dtraj_time_norm
            sc = (logit - (a + b * float(np.log1p(step_id)))) / sd
        else:
            sc = float(torch.sigmoid(torch.tensor(logit)).item())
        return sc, (v_last, v_txt)

    # ---------------- 主循环（基于官方 _run_eval_system2） ----------------
    def _run_eval_system2(self):  # noqa: C901
        self.model.eval()
        sucs, spls, oss, nes, ndtw = self.resume_from_output_path()
        bar = tqdm.tqdm(total=len(self.env.episodes), desc=f"Rank {self.rank}")
        ep_log_path = os.path.join(self.log_dir, f'episodes_rank{self.rank}.jsonl')

        while self.env.is_running:
            observations = self.env.reset()
            if not self.env.is_running or observations is None:
                break

            episode = self.env.get_current_episode()
            scene_id = episode.scene_id.split('/')[-2]
            episode_id = int(episode.episode_id)
            instruction = episode.instruction.instruction_text
            if self.seed_per_episode:
                random.seed(episode_id)  # 固定 conjunction 随机选择，保证后续 Oracle 对比可配对
            ref_path = np.asarray(episode.reference_path, dtype=np.float64)

            sim = self.env._env.sim
            agent_state = sim.get_agent_state()
            transformation_matrix = np.eye(4)
            transformation_matrix[:3, :3] = quaternion.as_rotation_matrix(agent_state.rotation)
            transformation_matrix[:3, 3] = agent_state.position
            follower = ShortestPathFollower(sim, 0.25, False)
            intrinsic_matrix = hve.get_intrinsic_matrix(
                self.config.habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor
            )
            initial_height = agent_state.position[1]

            step_id = 0
            rgb_list, action_seq, input_images, messages = [], [], [], []
            llm_outputs = ""
            goal, action, done = None, None, False
            forward_action = 0
            hist_start = 0          # 本周恒为 0；Oracle 实验时由触发器修改
            dev_run = 0
            triggers_used = 0
            last_trigger_t = -10**9
            rand_trigger_t = random.Random(episode_id + 100003).randint(20, 60)
            pending_interv = False
            dtraj_prev = None
            dtraj_mbar = None
            dtraj_run = 0
            steps = []
            pending_s2 = None
            z_t, z_lookdown, z_feats = [], [], {}
            pert_done = False
            pert_decoy_goal = None
            pert_t0, pert_t1, pert_pat = -1, -1, 'none'
            pert_steps_taken = 0
            pert_max_steps = 28
            pert_stop_dref = 2.6
            pert_trigger_t = 99999
            rng_p = None
            if self.perturb_mode == 'early_branch':
                rng_p = random.Random(episode_id + 99991)
                pert_trigger_t = rng_p.randint(8, 28)
                if rng_p.random() < 0.75:
                    pert_pat = 'nav_decoy_far'
                    pert_stop_dref = rng_p.uniform(2.4, 3.6)
                else:
                    pert_pat = 'nav_decoy_mild'
                    pert_stop_dref = rng_p.uniform(1.5, 2.2)

            while (not done) and (step_id <= self.max_steps_per_episode):
                rgb = observations["rgb"]
                depth = observations["depth"]
                x, y = observations["gps"]
                camera_yaw = observations["compass"][0]
                depth = filter_depth(depth.reshape(depth.shape[:2]), blur_type=None)
                depth = depth * (self._max_depth - self._min_depth) + self._min_depth
                depth = depth * 1000

                height = sim.get_agent_state().position[1] - initial_height
                camera_position = np.array([x, -y, self._camera_height + height])
                tf_camera_to_episodic = (
                    hve.xyz_yaw_pitch_to_tf_matrix(camera_position, camera_yaw, np.deg2rad(30))
                    @ hve.get_axis_align_matrix()
                )

                image = Image.fromarray(rgb).convert('RGB')
                if action == A.LOOKDOWN:
                    look_down_image = image
                else:
                    rgb_list.append(image.resize((self.model_args.resize_w, self.model_args.resize_h)))

                # ---------- Oracle 记忆介入 ----------
                if self.oracle_mode != 'none' and action != A.LOOKDOWN:
                    cur_pos = np.asarray(sim.get_agent_state().position, dtype=np.float64)
                    cur_dref, _, _ = polyline_distance(cur_pos, ref_path)
                    dev_run = (dev_run + 1) if cur_dref > self.oracle_d else 0
                    can_trig = (
                        triggers_used < self.oracle_max_triggers
                        and (step_id - last_trigger_t) >= self.oracle_cooldown
                    )
                    fire = (
                        (self.oracle_mode == 'reset' and can_trig and dev_run >= self.oracle_n)
                        or (self.oracle_mode == 'random_reset' and can_trig and step_id >= rand_trigger_t)
                    )
                    if fire:
                        hist_start = max(0, step_id - self.oracle_keep_k)
                        if self.oracle_interrupt:
                            action_seq = []
                            goal = None
                            messages = []
                            forward_action = 0
                        triggers_used += 1
                        last_trigger_t = step_id
                        dev_run = 0
                        pending_interv = True

                # ---------- NavMesh 引导受控岔路扰动（仅训练集采集，默认关闭）----------
                if (
                    self.perturb_mode == 'early_branch'
                    and (not pert_done)
                    and pert_decoy_goal is None
                    and action != A.LOOKDOWN
                    and step_id >= pert_trigger_t
                ):
                    cur_pos = np.asarray(sim.get_agent_state().position, dtype=np.float64)
                    cur_dref, _, _ = polyline_distance(cur_pos, ref_path)
                    if cur_dref <= 1.5:
                        goal_pos = np.asarray(episode.goals[0].position, dtype=np.float64)
                        decoy = self._sample_decoy_goal(sim, cur_pos, ref_path, goal_pos, pert_stop_dref, rng_p)
                        pert_done = True
                        if decoy is not None:
                            pert_decoy_goal = decoy
                            pert_t0 = step_id
                            action_seq = []
                            goal = None
                            forward_action = 0
                            messages = []
                            pending_s2 = None

                if pert_decoy_goal is not None:
                    cur_pos = np.asarray(sim.get_agent_state().position, dtype=np.float64)
                    cur_dref, _, _ = polyline_distance(cur_pos, ref_path)
                    p_act = follower.get_next_action(pert_decoy_goal)
                    if isinstance(p_act, torch.Tensor):
                        p_act = p_act.detach().cpu().numpy()[0]
                    if hasattr(p_act, '__len__'):
                        p_act = p_act[0]
                    p_act = int(p_act)
                    if p_act == A.STOP or pert_steps_taken >= pert_max_steps or (pert_steps_taken >= 4 and cur_dref >= pert_stop_dref):
                        pert_decoy_goal = None  # 到达目标偏离深度，不发 STOP，立刻交还给下方 S2 推理
                    else:
                        action = p_act
                        pert_t1 = step_id
                        pert_steps_taken += 1
                        steps.append(self._record(observations, step_id, action, ref_path, hist_start, {'pert': True}))
                        observations, _, done, _ = self.env.step(action)
                        step_id += 1
                        messages = []
                        continue

                # ---------- S2 推理 ----------
                if len(action_seq) == 0 and goal is None:
                    if action == A.LOOKDOWN:
                        sources = [{"from": "human", "value": ""}, {"from": "gpt", "value": ""}]
                        input_images += [look_down_image]
                        messages.append({'role': 'assistant', 'content': [{'type': 'text', 'text': llm_outputs}]})
                        input_img_id = -1
                        history_id = None  # 低头续轮
                    else:
                        sources = copy.deepcopy(self.conversation)
                        sources[0]["value"] = sources[0]["value"].replace('<instruction>.', instruction[:-1])
                        history_id = self._select_history(step_id, hist_start)
                        if history_id:
                            placeholder = (hve.DEFAULT_IMAGE_TOKEN + '\n') * len(history_id)
                            sources[0]["value"] += f' These are your historical observations: {placeholder}.'
                        input_images = [rgb_list[i] for i in history_id] + rgb_list[-1:]
                        input_img_id = 0

                    prompt = random.choice(self.conjunctions) + hve.DEFAULT_IMAGE_TOKEN
                    sources[0]["value"] += f" {prompt}."
                    parts = hve.split_and_clean(copy.deepcopy(sources[0]["value"]))
                    content = []
                    for part in parts:
                        if part == "<image>":
                            content.append({"type": "image", "image": input_images[input_img_id]})
                            input_img_id += 1
                        else:
                            content.append({"type": "text", "text": part})
                    messages.append({'role': 'user', 'content': content})

                    text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = self.processor(text=[text], images=input_images, return_tensors="pt").to(self.model.device)

                    if self.tap is not None:
                        self.tap.arm(inputs.input_ids[0] == self.image_token_id)
                    with torch.no_grad():
                        gen_out = self.model.generate(
                            **inputs, max_new_tokens=128, do_sample=False, use_cache=True,
                            past_key_values=None, return_dict_in_generate=True,
                            output_scores=True,
                        )
                    output_ids = gen_out.sequences
                    ents = [
                        float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
                        for sc in gen_out.scores
                        for p in (torch.softmax(sc[0].float(), dim=-1),)
                    ]
                    ent0 = ents[0] if ents else 0.0
                    ent_m = float(np.mean(ents)) if ents else 0.0
                    dtraj_p, dtraj_m = None, None
                    if self.tap is not None:
                        feats = self.tap.collect()
                        if self.save_zfeat:
                            z_t.append(step_id)
                            z_lookdown.append(history_id is None)
                            for k, v in feats.items():
                                z_feats.setdefault(k, []).append(v)

                        # ---------- 在线 D_traj 偏航早检 + RESET 重前向 ----------
                        if self.dtraj_net is not None and action != A.LOOKDOWN:
                            dtraj_p, dtraj_prev = self._score_dtraj(feats, dtraj_prev, step_id)
                            dtraj_mbar = dtraj_p if dtraj_mbar is None else (
                                self.dtraj_alpha * dtraj_p + (1.0 - self.dtraj_alpha) * dtraj_mbar
                            )
                            dtraj_m = dtraj_mbar
                            if self.dtraj_min_t <= step_id <= self.dtraj_max_t and dtraj_mbar > self.dtraj_tau:
                                dtraj_run += 1
                            else:
                                dtraj_run = 0
                            can_trig = (
                                triggers_used < self.dtraj_max_triggers
                                and (step_id - last_trigger_t) >= self.dtraj_cooldown
                            )
                            if can_trig and dtraj_run >= self.dtraj_consec:
                                # 作废旧候选 c_t，清空历史 (k=0)，重新前向生成 c_t'
                                hist_start = step_id
                                triggers_used += 1
                                last_trigger_t = step_id
                                dtraj_run = 0
                                dtraj_mbar = None
                                dtraj_prev = None
                                pending_interv = True
                                history_id = []
                                input_images = rgb_list[-1:]
                                sources2 = copy.deepcopy(self.conversation)
                                sources2[0]["value"] = (
                                    sources2[0]["value"].replace('<instruction>.', instruction[:-1]) + f" {prompt}."
                                )
                                parts2 = hve.split_and_clean(sources2[0]["value"])
                                content2 = [
                                    {"type": "image", "image": input_images[0]} if p == "<image>" else {"type": "text", "text": p}
                                    for p in parts2
                                ]
                                messages = [{'role': 'user', 'content': content2}]
                                text2 = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                                inputs = self.processor(text=[text2], images=input_images, return_tensors="pt").to(self.model.device)
                                with torch.no_grad():
                                    gen_out = self.model.generate(
                                        **inputs, max_new_tokens=128, do_sample=False, use_cache=True,
                                        past_key_values=None, return_dict_in_generate=True, output_scores=True,
                                    )
                                output_ids = gen_out.sequences
                                ents = [
                                    float(-(p * torch.log(p.clamp_min(1e-12))).sum().item())
                                    for sc in gen_out.scores
                                    for p in (torch.softmax(sc[0].float(), dim=-1),)
                                ]
                                ent0 = ents[0] if ents else 0.0
                                ent_m = float(np.mean(ents)) if ents else 0.0

                    llm_outputs = self.processor.tokenizer.decode(
                        output_ids[0][inputs.input_ids.shape[1]:], skip_special_tokens=True
                    )
                    pending_s2 = {
                        's2': True, 'out': llm_outputs, 'hist': history_id,
                        'ent0': round(ent0, 4), 'ent_m': round(ent_m, 4),
                    }
                    if dtraj_p is not None:
                        pending_s2['dp'] = round(dtraj_p, 4)
                        pending_s2['dm'] = round(dtraj_m, 4)
                    if pending_interv:
                        pending_s2['interv'] = True
                        pending_interv = False

                    if bool(re.search(r'\d', llm_outputs)):  # 像素目标
                        forward_action = 0
                        coord = [int(c) for c in re.findall(r'\d+', llm_outputs)]
                        pixel_goal = [int(coord[1]), int(coord[0])]
                        self.env.step(A.LOOKUP)
                        self.env.step(A.LOOKUP)
                        goal = hve.pixel_to_gps(pixel_goal, depth / 1000, intrinsic_matrix, tf_camera_to_episodic)
                        goal = (transformation_matrix @ np.array([-goal[1], 0, -goal[0], 1]))[:3]
                        if not sim.pathfinder.is_navigable(np.array(goal)):
                            goal = np.array(sim.pathfinder.snap_point(np.array(goal)))
                        pending_s2['pix'] = pixel_goal
                        pending_s2['goal3d'] = [round(float(v), 3) for v in goal]

                        action = follower.get_next_action(goal)
                        if action == A.STOP:
                            goal = None
                            action = A.LEFT  # 官方：防死锁
                            steps.append(self._record(observations, step_id, action, ref_path, hist_start, pending_s2))
                            pending_s2 = None
                            observations, _, done, _ = self.env.step(action)
                            step_id += 1
                            messages = []
                            continue
                    else:
                        action_seq = self.parse_actions(llm_outputs)

                # ---------- 执行动作 ----------
                if len(action_seq) != 0:
                    action = action_seq.pop(0)
                elif goal is not None:
                    action = follower.get_next_action(goal)
                    action = action.detach().cpu().numpy()[0] if isinstance(action, torch.Tensor) else action
                    action = action[0] if hasattr(action, "__len__") else action
                    forward_action += 1
                    if forward_action > hve.MAX_STEPS or action == A.STOP:
                        goal = None
                        messages = []
                        step_id += 1
                        forward_action = 0
                        continue
                else:
                    action = 0

                steps.append(self._record(observations, step_id, action, ref_path, hist_start, pending_s2))
                pending_s2 = None

                if action == A.LOOKDOWN:
                    self.env.step(action)
                    observations, _, done, _ = self.env.step(action)
                else:
                    observations, _, done, _ = self.env.step(action)
                    step_id += 1
                    messages = []

            # ---------- episode 结束 ----------
            bar.update(1)
            metrics = self.env.get_metrics()
            sucs.append(metrics['success'])
            spls.append(metrics['spl'])
            oss.append(metrics['oracle_success'])
            nes.append(metrics['distance_to_goal'])
            if 'ndtw' in metrics:
                ndtw.append(metrics['ndtw'])
            print(f"[yawrec] {scene_id}_{episode_id:04d} SR={metrics['success']} SPL={metrics['spl']:.3f} "
                  f"NE={metrics['distance_to_goal']:.2f} steps={step_id}", flush=True)

            result = {
                "scene_id": scene_id, "episode_id": episode_id,
                "success": metrics["success"], "spl": metrics["spl"],
                "os": metrics['oracle_success'], "ne": metrics["distance_to_goal"],
                "steps": step_id, "episode_instruction": instruction,
            }
            if 'ndtw' in metrics:
                result['ndtw'] = metrics['ndtw']
            with open(os.path.join(self.output_path, 'progress.json'), 'a') as f:
                f.write(json.dumps(result) + "\n")

            ep_log = dict(result)
            ep_log.update({
                'ref_path': ref_path.round(3).tolist(),
                'goal': [round(float(v), 3) for v in episode.goals[0].position],
                'steps_log': steps,
                'pert_t0': int(pert_t0), 'pert_t1': int(pert_t1), 'pert_pat': pert_pat,
            })
            with open(ep_log_path, 'a') as f:
                f.write(json.dumps(ep_log) + "\n")

            if self.tap is not None and z_t:
                arrays = {'t': np.array(z_t, dtype=np.int32), 'lookdown': np.array(z_lookdown, dtype=bool)}
                for k, vs in z_feats.items():
                    arrays[k] = np.stack(vs).astype(np.float16)
                np.savez_compressed(os.path.join(self.zfeat_dir, f'{scene_id}_{episode_id:04d}.npz'), **arrays)

        self.env.close()
        return (
            torch.tensor(sucs).to(self.device),
            torch.tensor(spls).to(self.device),
            torch.tensor(oss).to(self.device),
            torch.tensor(nes).to(self.device),
            torch.tensor(ndtw).to(self.device) if ndtw else None,
        )


# 手动注册（不用官方装饰器，避免类名变 None）
Evaluator.evaluators['habitat_vln_yawlog'] = YawLogEvaluator