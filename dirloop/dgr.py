"""Diagnostic Gradient Rebalancing (DGR / DGR-S)."""

import torch


class DiagnosticGradientRebalancing:
    def __init__(
        self,
        alpha=0.2,
        tau_dir=1.0,
        schedule_mode='min',
        clip_min=0.8,
        clip_max=1.2,
        var_decay=0.95,
        var_warmup_steps=50,
    ):
        self.alpha = float(alpha)
        self.tau_dir = float(tau_dir)
        self.schedule_mode = str(schedule_mode)
        self.clip_min = float(clip_min)
        self.clip_max = float(clip_max)
        self.var_decay = float(var_decay)
        self.var_warmup_steps = int(var_warmup_steps)
        self.last_debug = {}
        self._dir_mean = 0.0
        self._dir_var = 0.0
        self._dir_var_ref = None
        self._dir_step_count = 0

    def _as_scalar(self, x):
        if torch.is_tensor(x):
            x = x.detach().float()
            if x.numel() > 1:
                x = x.mean()
            return x
        return torch.tensor(float(x), dtype=torch.float32)

    def _to_float(self, x):
        if torch.is_tensor(x):
            x = x.detach()
            if x.numel() > 1:
                x = x.mean()
            return float(x.item())
        return float(x)

    def update_dir_stats(self, dir_val):
        if dir_val is None:
            return
        try:
            x = self._to_float(dir_val)
        except Exception:
            return
        decay = self.var_decay
        if self._dir_step_count == 0:
            self._dir_mean = x
            self._dir_var = 0.0
        else:
            new_mean = decay * self._dir_mean + (1.0 - decay) * x
            new_var = decay * self._dir_var + (1.0 - decay) * (x - new_mean) ** 2
            self._dir_mean = new_mean
            self._dir_var = new_var
        self._dir_step_count += 1
        if self._dir_step_count >= self.var_warmup_steps:
            if self._dir_var_ref is None:
                self._dir_var_ref = max(self._dir_var, 1e-8)
            else:
                self._dir_var_ref = max(self._dir_var_ref, self._dir_var)

    def schedule_factor(self, epoch, end_epoch):
        end_ep = max(1, int(end_epoch))
        s_linear = max(0.0, 1.0 - float(epoch) / float(end_ep))
        if self._dir_var_ref is None or self._dir_var_ref <= 0.0:
            s_var = 1.0
        else:
            s_var = max(0.0, min(1.0, float(self._dir_var) / float(self._dir_var_ref)))
        if self.schedule_mode == 'linear':
            s = s_linear
        elif self.schedule_mode == 'variance':
            s = s_var
        else:
            s = min(s_linear, s_var)
        self.last_debug.update({
            'schedule_mode': self.schedule_mode,
            's_linear': s_linear,
            's_var': s_var,
            's_effective': s,
        })
        return s

    def compute_weights(self, dir_val):
        d = self._as_scalar(dir_val)
        temp = max(self.tau_dir, 1e-6)
        xi = torch.tanh(d / temp)
        w_a = (1.0 - self.alpha * xi).clamp(self.clip_min, self.clip_max)
        w_v = (1.0 + self.alpha * xi).clamp(self.clip_min, self.clip_max)
        self.last_debug.update({
            'xi': float(xi.item()),
            'weight_a': float(w_a.item()),
            'weight_v': float(w_v.item()),
        })
        return w_a, w_v

    def modulate_gradients(self, model, w_a, w_v):
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            n = name.lower()
            if ('audio' in n) or ('spec' in n) or ('encoder.0' in n):
                p.grad.mul_(w_a)
            elif ('visual' in n) or ('image' in n) or ('video' in n) or ('encoder.1' in n):
                p.grad.mul_(w_v)


def per_sample_weights(dir_per_sample, alpha_ps, tau_dir, schedule, clip_min, clip_max):
    """DGR-S: per-sample weights from DIR^{(i)}."""
    ap = dir_per_sample.detach().float()
    if ap.dim() == 0:
        ap = ap.unsqueeze(0)
    temp = max(float(tau_dir), 1e-6)
    signal = torch.tanh(ap / temp)
    s = float(schedule)
    w_a = (1.0 - alpha_ps * s * signal).clamp(clip_min, clip_max)
    w_v = (1.0 + alpha_ps * s * signal).clamp(clip_min, clip_max)
    return w_a, w_v


def register_per_sample_hooks(token_a, token_v, w_a, w_v):
    w_a_b11 = w_a.view(-1, 1, 1)
    w_v_b11 = w_v.view(-1, 1, 1)

    def _hook_a(grad):
        return grad * w_a_b11.to(grad.dtype)

    def _hook_v(grad):
        return grad * w_v_b11.to(grad.dtype)

    token_a.register_hook(_hook_a)
    token_v.register_hook(_hook_v)
