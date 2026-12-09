import argparse
import glob
import gzip
import json
import os
import shutil
import subprocess
import textwrap
import time

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("HABITAT_SIM_LOG", "quiet")

import habitat_sim
import numpy as np
import quaternion
from PIL import Image, ImageDraw, ImageFont

from yawrec.analyze_baseline import load_episodes, motion_steps


def quat_from_coeff(coeffs):
    # Habitat JSON 为 [x, y, z, w]，numpy-quaternion 为 (w, x, y, z)
    return quaternion.quaternion(float(coeffs[3]), float(coeffs[0]), float(coeffs[1]), float(coeffs[2]))


def rot_y(rad):
    return quaternion.from_rotation_vector(np.array([0.0, float(rad), 0.0]))


def find_glb(sc, scene_id_str):
    cands = [
        f'data/scene_data/mp3d_ce/mp3d/{sc}/{sc}.glb',
        os.path.join('data/scene_data/mp3d_ce', scene_id_str),
        scene_id_str,
    ]
    for p in cands:
        if os.path.isfile(p):
            return p
    hits = glob.glob(f'data/**/{sc}.glb', recursive=True)
    if hits:
        return hits[0]
    raise FileNotFoundError(f'找不到场景 {sc} 的 .glb 文件，已检查: {cands}')


def make_sim(glb_path, gpu_id=0):
    sim_cfg = habitat_sim.SimulatorConfiguration()
    sim_cfg.scene_id = glb_path
    sim_cfg.gpu_device_id = gpu_id
    sim_cfg.enable_physics = False
    if hasattr(sim_cfg, 'load_semantic_mesh'):
        sim_cfg.load_semantic_mesh = False

    rgb_spec = habitat_sim.CameraSensorSpec()
    rgb_spec.uuid = 'rgb'
    rgb_spec.sensor_type = habitat_sim.SensorType.COLOR
    rgb_spec.resolution = [480, 640]
    rgb_spec.position = [0.0, 1.25, 0.0]
    rgb_spec.hfov = 79.0

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [rgb_spec]
    return habitat_sim.Simulator(habitat_sim.Configuration(sim_cfg, [agent_cfg]))


def load_font(size):
    for p in [
        '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
        '/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf',
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def ref_path_dense(ref_pts, step=0.2):
    out = []
    for i in range(len(ref_pts) - 1):
        a, b = ref_pts[i], ref_pts[i + 1]
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        for k in range(n):
            out.append(a + (b - a) * (k / n))
    out.append(ref_pts[-1])
    return np.asarray(out, dtype=np.float32)


def draw_topdown(ref_pts, keep_pts, reset_pts, iv_pos, cur_k, cur_r, size=240):
    img = Image.new('RGB', (size, size), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    all_xz = np.vstack([ref_pts[:, [0, 2]], keep_pts[:, [0, 2]], reset_pts[:, [0, 2]]])
    mn, mx = all_xz.min(axis=0), all_xz.max(axis=0)
    span = max(float(np.max(mx - mn)), 2.0)
    pad = 22
    scale = (size - 2 * pad) / span
    cx, cz = (mn[0] + mx[0]) / 2.0, (mn[1] + mx[1]) / 2.0

    def to_px(p):
        x = size / 2.0 + (float(p[0]) - cx) * scale
        y = size / 2.0 + (float(p[2]) - cz) * scale
        return (int(round(x)), int(round(y)))

    draw.rectangle([0, 0, size - 1, size - 1], outline=(203, 213, 225), width=2)
    r_px = [to_px(p) for p in ref_path_dense(ref_pts)]
    for i in range(0, len(r_px) - 1, 2):
        draw.line([r_px[i], r_px[i + 1]], fill=(148, 163, 184), width=3)

    sx, sy = to_px(ref_pts[0])
    gx, gy = to_px(ref_pts[-1])
    draw.ellipse([sx - 5, sy - 5, sx + 5, sy + 5], fill=(100, 116, 139), outline=(255, 255, 255), width=1)
    draw.ellipse([gx - 7, gy - 7, gx + 7, gy + 7], fill=(22, 163, 74), outline=(255, 255, 255), width=2)

    if len(cur_k) >= 2:
        draw.line([to_px(p) for p in cur_k], fill=(37, 99, 235), width=3)
    if len(cur_r) >= 2:
        draw.line([to_px(p) for p in cur_r], fill=(220, 38, 38), width=3)

    if iv_pos is not None:
        ix, iy = to_px(iv_pos)
        draw.polygon([(ix, iy - 7), (ix + 7, iy), (ix, iy + 7), (ix - 7, iy)],
                     fill=(234, 179, 8), outline=(113, 63, 18))

    kx, ky = to_px(cur_k[-1])
    rx, ry = to_px(cur_r[-1])
    draw.ellipse([kx - 5, ky - 5, kx + 5, ky + 5], fill=(37, 99, 235), outline=(255, 255, 255), width=2)
    draw.ellipse([rx - 5, ry - 5, rx + 5, ry + 5], fill=(220, 38, 38), outline=(255, 255, 255), width=2)

    f = load_font(11)
    draw.rectangle([4, 4, size - 5, 22], fill=(255, 255, 255))
    draw.text((8, 6), "Ref(Gray)  KEEP(Blue)  RESET(Red)  Goal(Green)", fill=(30, 41, 59), font=f)
    return img


def render_pair(ep_dict, b_ep, o_ep, tag, out_dir, stride=2, gpu_id=0):
    t0 = time.time()
    os.makedirs(out_dir, exist_ok=True)
    sc = b_ep['scene_id']
    glb_path = find_glb(sc, ep_dict['scene_id'])
    print(f"  [sim] 加载场景 GLB: {glb_path}", flush=True)
    sim = make_sim(glb_path, gpu_id=gpu_id)
    agent = sim.initialize_agent(0)
    print(f"  [sim] 场景就绪 ({time.time()-t0:.1f}s)", flush=True)

    q0 = quat_from_coeff(ep_dict['start_rotation'])
    ref_pts = np.asarray(ep_dict['reference_path'], dtype=np.float32)
    instr_obj = ep_dict.get('instruction', '')
    instr = instr_obj['instruction_text'] if isinstance(instr_obj, dict) else str(instr_obj)

    bm = motion_steps(b_ep)
    om = motion_steps(o_ep)
    iv_steps = [s for s in o_ep['steps_log'] if s.get('interv')]
    t_iv = int(iv_steps[0]['t']) if iv_steps else -1
    iv_idx = next((i for i, s in enumerate(om) if int(s['t']) >= t_iv), -1)
    iv_pos = np.asarray(om[iv_idx]['pos'], dtype=np.float32) if iv_idx >= 0 else None

    keep_all = np.asarray([s['pos'] for s in bm], dtype=np.float32)
    reset_all = np.asarray([s['pos'] for s in om], dtype=np.float32)

    b_succ, o_succ = int(b_ep['success'] == 1), int(o_ep['success'] == 1)
    b_ne = float(b_ep.get('ne', b_ep.get('distance_to_goal', 0.0)))
    o_ne = float(o_ep.get('ne', o_ep.get('distance_to_goal', 0.0)))
    b_spl, o_spl = float(b_ep['spl']), float(o_ep['spl'])

    def get_rgb(step_dict):
        st = habitat_sim.AgentState()
        st.position = np.asarray(step_dict['pos'], dtype=np.float32)
        st.rotation = q0 * rot_y(float(step_dict['yaw']))
        agent.set_state(st, infer_sensor_states=True)
        rgb = sim.get_sensor_observations()['rgb'][:, :, :3]
        return Image.fromarray(rgb).resize((420, 315), Image.BILINEAR)

    f_title, f_sub, f_big = load_font(15), load_font(13), load_font(18)

    max_len = max(len(bm), len(om))
    idxs = list(range(0, max_len, stride))
    if idxs[-1] != max_len - 1:
        idxs.append(max_len - 1)
    if iv_idx >= 0 and iv_idx not in idxs:
        idxs.append(iv_idx)
        idxs.sort()

    frames = []
    W, H = 1120, 445
    wrapped_instr = textwrap.wrap(f"Instruction: {instr}", width=108)[:2]

    for fi, i in enumerate(idxs, 1):
        ik = min(i, len(bm) - 1)
        ir = min(i, len(om) - 1)
        sk, sr = bm[ik], om[ir]
        img_k = get_rgb(sk)
        img_r = get_rgb(sr)
        td = draw_topdown(ref_pts, keep_all, reset_all, iv_pos, keep_all[:ik + 1], reset_all[:ir + 1], size=240)

        canvas = Image.new('RGB', (W, H), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)

        draw.rectangle([0, 0, W, 68], fill=(15, 23, 42))
        hdr = f"[{tag}] Scene={sc} Ep={b_ep['episode_id']} | Trigger RESET at t={t_iv}"
        draw.text((16, 8), hdr, fill=(250, 204, 21), font=f_title)
        for li, line in enumerate(wrapped_instr):
            draw.text((16, 30 + li * 17), line, fill=(226, 232, 240), font=f_sub)

        canvas.paste(img_k, (14, 80))
        canvas.paste(td, (440, 118))
        canvas.paste(img_r, (686, 80))

        k_done = (i >= len(bm) - 1)
        r_done = (i >= len(om) - 1)
        k_col = (22, 163, 74) if (k_done and b_succ) else ((220, 38, 38) if k_done else (37, 99, 235))
        r_col = (22, 163, 74) if (r_done and o_succ) else ((220, 38, 38) if r_done else (234, 88, 12))

        k_txt = f"Baseline (KEEP) | t={sk['t']:3d} | d_ref={sk['d_ref']:.2f}m"
        if k_done:
            k_txt += f" | {'SUCC' if b_succ else 'FAIL'} (NE={b_ne:.2f}m, SPL={b_spl:.2f})"
        r_txt = f"Intervention (RESET k=0) | t={sr['t']:3d} | d_ref={sr['d_ref']:.2f}m"
        if r_done:
            r_txt += f" | {'SUCC' if o_succ else 'FAIL'} (NE={o_ne:.2f}m, SPL={o_spl:.2f})"

        draw.rectangle([14, 402, 434, 434], fill=k_col)
        draw.text((22, 410), k_txt, fill=(255, 255, 255), font=f_sub)
        draw.rectangle([686, 402, 1106, 434], fill=r_col)
        draw.text((694, 410), r_txt, fill=(255, 255, 255), font=f_sub)

        if i == iv_idx:
            draw.rectangle([686, 80, 1106, 118], fill=(220, 38, 38))
            draw.text((712, 88), ">>> ALARM: CLEAR HISTORY (k=0) <<<", fill=(255, 255, 255), font=f_big)
            for _ in range(10):
                frames.append(canvas.copy())
        else:
            frames.append(canvas)

        if fi % 20 == 0 or fi == len(idxs):
            print(f"  [render] 渲染进度 {fi}/{len(idxs)} ({time.time()-t0:.1f}s)", flush=True)

    sim.close()

    for _ in range(12):
        frames.append(frames[-1].copy())

    gif_path = os.path.join(out_dir, f'{tag}.gif')
    png_path = os.path.join(out_dir, f'{tag}_final.png')
    mp4_path = os.path.join(out_dir, f'{tag}.mp4')

    print(f"  [save] 写出 PNG / GIF ({len(frames)} 帧)...", flush=True)
    frames[-1].save(png_path)
    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=160, loop=0)
    print(f"  已保存: {gif_path} & {png_path} ({time.time()-t0:.1f}s)", flush=True)

    if shutil.which('ffmpeg'):
        tmp_dir = os.path.join(out_dir, f'_tmp_{tag}')
        os.makedirs(tmp_dir, exist_ok=True)
        for fi, fr in enumerate(frames):
            fr.save(os.path.join(tmp_dir, f'{fi:05d}.png'))
        cmd = [
            'ffmpeg', '-y', '-loglevel', 'error', '-framerate', '6',
            '-i', os.path.join(tmp_dir, '%05d.png'),
            '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '22', mp4_path,
        ]
        if subprocess.call(cmd) == 0:
            print(f"  已保存: {mp4_path} (H.264 MP4, 可直接拖进 PPT)", flush=True)
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base_dir', default='./logs/yawrec/s2_baseline')
    ap.add_argument('--reset_dir', default='./logs/yawrec/oracle_reset_k0')
    ap.add_argument('--rescue_ep', default='2azQ1b91cZZ:62', help='格式 scene:eid')
    ap.add_argument('--damage_ep', default='', help='留空则自动选最直观的 S->F 反例')
    ap.add_argument('--out_dir', default='./logs/yawrec/demos')
    ap.add_argument('--gpu_id', type=int, default=0)
    args = ap.parse_args()

    B = {(e['scene_id'], int(e['episode_id'])): e for e in load_episodes(args.base_dir)}
    O = {(e['scene_id'], int(e['episode_id'])): e for e in load_episodes(args.reset_dir)}

    dmg_cands = []
    for k, o in O.items():
        if k not in B:
            continue
        b = B[k]
        iv = [s for s in o['steps_log'] if s.get('interv')]
        if not iv:
            continue
        if int(b['success'] == 1) == 1 and int(o['success'] == 1) == 0:
            b_ne = float(b.get('ne', b.get('distance_to_goal', 0.0)))
            o_ne = float(o.get('ne', o.get('distance_to_goal', 0.0)))
            t_iv = int(iv[0]['t'])
            n_b, n_o = len(motion_steps(b)), len(motion_steps(o))
            if 40 <= n_b <= 130 and 40 <= n_o <= 160 and t_iv >= 25:
                score = (o_ne - b_ne) + 2.0 * float(b['spl'])
                dmg_cands.append((score, k, t_iv, b_ne, o_ne, n_b, n_o))
    dmg_cands.sort(reverse=True)
    print("=== Top-5 盲清误伤 (S->F) 候选反例 ===", flush=True)
    for sc, k, t_iv, bne, one, nb, no in dmg_cands[:5]:
        print(f"  {k[0]}:{k[1]} | t_iv={t_iv:3d} | KEEP NE={bne:.2f}m ({nb}步) -> RESET NE={one:.2f}m ({no}步)")

    rsc_sc, rsc_id = args.rescue_ep.split(':')
    k_rescue = (rsc_sc, int(rsc_id))
    if args.damage_ep:
        dsc, did = args.damage_ep.split(':')
        k_damage = (dsc, int(did))
    else:
        k_damage = dmg_cands[0][1]

    with gzip.open('data/vln_ce/raw_data/r2r/val_unseen/val_unseen.json.gz', 'rt', encoding='utf-8') as f:
        ep_meta = {(ep['scene_id'].split('/')[-2], int(ep['episode_id'])): ep for ep in json.load(f)['episodes']}

    print(f"\n[Demo 1/2] 渲染清空救活正例 (F->S): {k_rescue}", flush=True)
    render_pair(ep_meta[k_rescue], B[k_rescue], O[k_rescue], 'demo_rescue_F2S', args.out_dir, stride=2, gpu_id=args.gpu_id)

    print(f"\n[Demo 2/2] 渲染盲清误伤反例 (S->F): {k_damage}", flush=True)
    render_pair(ep_meta[k_damage], B[k_damage], O[k_damage], 'demo_damage_S2F', args.out_dir, stride=2, gpu_id=args.gpu_id)

    print(f"\n全部 Demo 渲染完成，输出目录: {args.out_dir}", flush=True)


if __name__ == '__main__':
    main()