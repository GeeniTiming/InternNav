import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from yawrec.analyze_baseline import auroc
from yawrec.hooks import find_decoder_layers

CACHE_ROOT = '/mnt/data8t_new/geenitiming/yawrec_rgb_cache'
PROMPT_TMPL = (
    "You are an autonomous navigation assistant. Your task is to <instruction>. "
    "Where should you go next to stay on track? Please output the next waypoint's "
    "coordinates in the image. Please output STOP when you have successfully completed the task."
)


class _EarlyStopL23(Exception):
    pass


class LoRALinear(nn.Module):
    """零侵入轻量 LoRA 封装，支持在线一键开关 (enabled=False 时 100% 退回原冻结基座)。"""
    def __init__(self, base: nn.Linear, r=8, alpha=16.0, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout)
        self.lora_A = nn.Parameter(torch.empty(r, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if not self.enabled:
            return out
        dx = self.drop(x.float())
        delta = (dx @ self.lora_A.t()) @ self.lora_B.t()
        return out + (delta * self.scale).to(out.dtype)


class AttentiveJudgeHead(nn.Module):
    """在未池化 L23 序列上做跨模态注意力池化 + 末 token 融合，输出偏航 logit。"""
    def __init__(self, dim=3584, hidden=256):
        super().__init__()
        self.attn_score = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 1))
        self.cls = nn.Sequential(
            nn.LayerNorm(dim * 2),
            nn.Linear(dim * 2, hidden),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden, 1),
        )

    def forward(self, h):  # h: [1, L, D]
        hf = h[0].float()
        w = torch.softmax(self.attn_score(hf).squeeze(-1), dim=0)
        pooled = (w.unsqueeze(-1) * hf).sum(dim=0)
        feat = torch.cat([pooled, hf[-1]], dim=-1)
        return self.cls(feat).squeeze(-1)


class JudgeDataset(Dataset):
    def __init__(self, items, processor):
        self.items = items
        self.processor = processor

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        x = self.items[idx]
        imgs = [
            Image.open(os.path.join(CACHE_ROOT, x['src'], f"{x['sc']}_{x['eid']:04d}", f'{ft:04d}.jpg')).convert('RGB')
            for ft in x['frame_ts']
        ]
        instr = x['instr'].rstrip('.')
        n_hist = len(imgs) - 1
        content = [{"type": "text", "text": PROMPT_TMPL.replace('<instruction>', instr)}]
        if n_hist > 0:
            content.append({"type": "text", "text": " These are your historical observations: "})
            for im in imgs[:-1]:
                content.append({"type": "image", "image": im})
                content.append({"type": "text", "text": "\n"})
            content.append({"type": "text", "text": "."})
        content.append({"type": "text", "text": " in front of you is "})
        content.append({"type": "image", "image": imgs[-1]})
        content.append({"type": "text", "text": "."})

        messages = [{'role': 'user', 'content': content}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=imgs, return_tensors='pt')
        return inputs, float(x['y_dev']), float(x['y_dev_fail']), int(x['t'])


def collate_one(batch):
    return batch[0]


def inject_top_lora(model, layer_range=(20, 24), r=8, alpha=16.0):
    for p in model.parameters():
        p.requires_grad_(False)
    layers, path = find_decoder_layers(model)
    lora_mods = {}
    for li in range(layer_range[0], layer_range[1]):
        attn = layers[li].self_attn
        for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
            orig = getattr(attn, name)
            wrapped = LoRALinear(orig, r=r, alpha=alpha, dropout=0.05).to(orig.weight.device)
            setattr(attn, name, wrapped)
            lora_mods[f'L{li}.{name}'] = wrapped
    return layers, lora_mods, path


def forward_to_l23(model, layers, inputs, stop_layer=23):
    cap = {}

    def _hook(module, args, output):
        cap['h'] = output[0] if isinstance(output, tuple) else output
        raise _EarlyStopL23()

    handle = layers[stop_layer].register_forward_hook(_hook)
    try:
        model(**inputs, use_cache=False)
    except _EarlyStopL23:
        pass
    finally:
        handle.remove()
    return cap['h']


@torch.no_grad()
def evaluate(model, layers, head, loader, device):
    head.eval()
    for m in model.modules():
        if isinstance(m, LoRALinear):
            m.eval()
    scores, y_dev, y_df, ts = [], [], [], []
    for inputs, yd, ydf, t in loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
        h = forward_to_l23(model, layers, inputs, stop_layer=23)
        logit = float(head(h).item())
        scores.append(logit)
        y_dev.append(yd)
        y_df.append(ydf)
        ts.append(t)
    return auroc(y_dev, scores), auroc(y_df, scores), np.asarray(scores), np.asarray(y_dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model_path', default='checkpoints/InternVLA-N1-System2')
    ap.add_argument('--manifest', default=os.path.join(CACHE_ROOT, 'lora_manifest_v1.json'))
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--accum', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--r', type=int, default=8)
    ap.add_argument('--smoke', action='store_true', help='仅跑 32 步冒烟检查显存与梯度')
    ap.add_argument('--out', default='./logs/yawrec/lora_judge_l20_23.pt')
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42)
    random.seed(42)
    device = torch.device('cuda:0')

    data = json.load(open(args.manifest))
    tr_items, sel_items, val_items = data['train'], data['select'], data['val_diag']
    if args.smoke:
        tr_items, sel_items, val_items = tr_items[:32], sel_items[:20], val_items[:20]

    print(f'[LoRA Judge] 加载冻结基座 {args.model_path} ...', flush=True)
    processor = AutoProcessor.from_pretrained(args.model_path)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_path, torch_dtype=torch.bfloat16, attn_implementation='flash_attention_2',
        device_map={'': device},
    )
    model.eval()

    layers, lora_mods, lpath = inject_top_lora(model, layer_range=(20, 24), r=args.r, alpha=args.r * 2)
    dim = model.config.hidden_size
    head = AttentiveJudgeHead(dim=dim, hidden=256).to(device)

    tot_params = sum(p.numel() for p in model.parameters())
    train_params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    n_train = sum(p.numel() for p in train_params)
    print(f'[LoRA Judge] 路径={lpath} | LoRA层=20..23 (r={args.r}) | '
          f'可训练参数={n_train/1e6:.2f}M / {tot_params/1e9:.2f}B ({n_train/tot_params*100:.3f}%)', flush=True)

    tr_loader = DataLoader(JudgeDataset(tr_items, processor), batch_size=1, shuffle=True, num_workers=4, collate_fn=collate_one)
    sel_loader = DataLoader(JudgeDataset(sel_items, processor), batch_size=1, shuffle=False, num_workers=4, collate_fn=collate_one)
    val_loader = DataLoader(JudgeDataset(val_items, processor), batch_size=1, shuffle=False, num_workers=4, collate_fn=collate_one)

    opt = torch.optim.AdamW(train_params, lr=args.lr, weight_decay=1e-2)
    tot_updates = max(1, (len(tr_items) * args.epochs) // args.accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=tot_updates)
    loss_fn = nn.BCEWithLogitsLoss()

    best_sel = -1.0
    best_state = None
    eval_every = 16 if args.smoke else max(1000, len(tr_items) // 2)
    step = 0

    for ep in range(1, (1 if args.smoke else args.epochs) + 1):
        head.train()
        for m in lora_mods.values():
            m.train()
        opt.zero_grad()
        run_loss = 0.0

        for i, (inputs, yd, ydf, t) in enumerate(tr_loader, 1):
            inputs = {k: v.to(device, non_blocking=True) for k, v in inputs.items()}
            h = forward_to_l23(model, layers, inputs, stop_layer=23)
            logit = head(h)
            target = torch.tensor(yd, dtype=torch.float32, device=device)
            loss = loss_fn(logit, target) / args.accum
            loss.backward()
            run_loss += float(loss.item()) * args.accum
            step += 1

            if i % args.accum == 0 or i == len(tr_loader):
                torch.nn.utils.clip_grad_norm_(train_params, 1.0)
                opt.step()
                opt.zero_grad()
                sched.step()

            if step % (16 if args.smoke else 500) == 0:
                mem = torch.cuda.max_memory_allocated(device) / 1024**3
                print(f'  [Ep {ep} | step {step:5d}] loss={run_loss/min(i,500):.4f} | '
                      f'peak_VRAM={mem:.1f}GB | {time.time()-t0:.0f}s', flush=True)
                run_loss = 0.0

            if step % eval_every == 0 or i == len(tr_loader):
                sel_d, sel_df, _, _ = evaluate(model, layers, head, sel_loader, device)
                val_d, val_df, _, _ = evaluate(model, layers, head, val_loader, device)
                print(f'  >>> [EVAL Ep {ep} step {step}] Select(6) matched-t: d>2={sel_d:.4f} (d&F={sel_df:.4f}) | '
                      f'Val_diag(11) matched-t: d>2={val_d:.4f} (d&F={val_df:.4f}) | {time.time()-t0:.0f}s', flush=True)
                if sel_d > best_sel:
                    best_sel = sel_d
                    best_state = {
                        'r': args.r, 'alpha': args.r * 2, 'layer_range': (20, 24), 'dim': dim,
                        'lora': {k: {'A': m.lora_A.detach().cpu().clone(), 'B': m.lora_B.detach().cpu().clone()}
                                 for k, m in lora_mods.items()},
                        'head': {k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                        'best_sel_auc': best_sel,
                    }
                    if not args.smoke:
                        torch.save(best_state, args.out)
                head.train()
                for m in lora_mods.values():
                    m.train()

    print(f'\n=== 完成！Select(6) 最优 matched-t AUROC = {best_sel:.4f} (总耗时 {time.time()-t0:.1f}s) ===', flush=True)
    if not args.smoke:
        print(f'已保存轻量 LoRA 判别器权重 (~15MB) 到 {args.out}', flush=True)


if __name__ == '__main__':
    main()