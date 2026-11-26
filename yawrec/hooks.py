import numpy as np
import torch


def find_decoder_layers(model):
    """兼容不同 transformers 版本的 Qwen2.5-VL 结构。"""
    candidates = [
        "model.language_model.layers",  # transformers >= 4.52
        "model.layers",                 # 较老版本
        "language_model.model.layers",
        "language_model.layers",
    ]
    for path in candidates:
        obj, ok = model, True
        for name in path.split('.'):
            if not hasattr(obj, name):
                ok = False
                break
            obj = getattr(obj, name)
        if ok and isinstance(obj, torch.nn.ModuleList):
            return obj, path
    raise RuntimeError("找不到 decoder layers，请 print(model) 检查结构")


class LayerTap:
    """只在 generate 的 prefill（整段 prompt 前向）时抓取指定层，decode 阶段忽略。
    每层存三种池化：last=最后一个 token，img=图像 token 均值，txt=非图像 token 均值。"""

    KINDS = ('last', 'img', 'txt')

    def __init__(self, model, layer_ids):
        layers, path = find_decoder_layers(model)
        n = len(layers)
        self.layer_ids = sorted({i % n for i in layer_ids})
        print(f"[LayerTap] 结构路径 {path}，共 {n} 层，抓取层 {self.layer_ids}", flush=True)
        self._armed = False
        self._mask = None
        self._buf = {}
        self.handles = [layers[i].register_forward_hook(self._make_hook(i)) for i in self.layer_ids]

    def _make_hook(self, idx):
        def hook(module, args, output):
            if not self._armed or idx in self._buf:
                return
            h = output[0] if isinstance(output, (tuple, list)) else output
            if h.dim() != 3 or h.shape[1] <= 1:  # decode 步，跳过
                return
            h = h[0].float()
            nan = torch.full((h.shape[-1],), float('nan'), device=h.device)
            feat = {'last': h[-1], 'img': nan, 'txt': nan}
            m = self._mask
            if m is not None and m.shape[0] == h.shape[0]:
                m = m.to(h.device)
                if m.any():
                    feat['img'] = h[m].mean(0)
                if (~m).any():
                    feat['txt'] = h[~m].mean(0)
            self._buf[idx] = {k: v.to(torch.float16).cpu().numpy() for k, v in feat.items()}

        return hook

    def arm(self, image_mask):
        self._mask = image_mask
        self._buf = {}
        self._armed = True

    def collect(self):
        self._armed = False
        out = {}
        for idx in self.layer_ids:
            for k in self.KINDS:
                out[f"L{idx}_{k}"] = self._buf.get(idx, {}).get(k)
        self._buf = {}
        return out