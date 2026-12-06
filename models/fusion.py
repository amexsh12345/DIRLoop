"""Cross-modal attention fusion with DIR measurement and QES correction."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.init import trunc_normal_

from utils import defaults as FD


class AttnFusion(nn.Module):
    def __init__(self, embed_dim=768, output_dim=100, num_heads=1, args=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.attn = MultiHeadAttention(embed_dim=embed_dim, num_heads=num_heads, dropout=0.2)
        self.FC = nn.Linear(embed_dim, output_dim)
        self._init_qes_cfg(args)
        self.register_buffer('qes_epoch', torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer('qes_step', torch.tensor(0, dtype=torch.long), persistent=False)
        self.register_buffer('ema_target', torch.zeros(self.embed_dim), persistent=False)
        self.register_buffer('ema_target_inited', torch.tensor(0, dtype=torch.uint8), persistent=False)
        self.register_buffer('ema_strength', torch.tensor(0.0), persistent=False)
        self.register_buffer('ema_strength_inited', torch.tensor(0, dtype=torch.uint8), persistent=False)
        self.register_buffer('dir_mean', torch.tensor(0.0), persistent=False)
        self.register_buffer('dir_sq_mean', torch.tensor(0.0), persistent=False)
        self.register_buffer('dir_stats_inited', torch.tensor(0, dtype=torch.uint8), persistent=False)
        self.register_buffer('cache_inited', torch.tensor(0, dtype=torch.uint8), persistent=False)
        self.register_buffer('cached_target', torch.zeros(self.embed_dim), persistent=False)
        self.register_buffer('cached_strength', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_strength_raw', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_dir', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_abs_dir', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_dir_controller', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_abs_dir_controller', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_dir_mean', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_dir_std', torch.tensor(1.0), persistent=False)
        self.register_buffer('cached_alpha', torch.tensor(0.5), persistent=False)
        self.register_buffer('cached_warmup_mult', torch.tensor(1.0), persistent=False)
        self.register_buffer('cached_cos_a', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_cos_v', torch.tensor(0.0), persistent=False)
        self.register_buffer('cached_avg_ka', torch.zeros(self.embed_dim), persistent=False)
        self.register_buffer('cached_avg_kv', torch.zeros(self.embed_dim), persistent=False)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        trunc_normal_(self.cls_token, std=0.02)

    def _init_qes_cfg(self, args):
        self.qes_enabled = False if args is None else bool(getattr(args, 'qes_enabled', False))
        self.eval_use_qes = False if args is None else bool(getattr(args, 'eval_use_qes', False))
        self.s_max = 0.10 if args is None else float(getattr(args, 's_max', 0.10))
        self.beta = 0.0 if args is None else float(getattr(args, 'beta', 0.0))
        if self.beta < 0:
            self.beta = 0.0
        self.kappa = 1.0 if args is None else float(getattr(args, 'kappa', 1.0))
        self.controller_eps = FD.CONTROLLER_EPS
        self.dir_stat_decay = (
            FD.DIR_STAT_DECAY if args is None
            else float(getattr(args, 'dir_stat_decay', FD.DIR_STAT_DECAY))
        )
        self.dir_norm_eps = FD.DIR_NORM_EPS
        self.dir_norm_clip = 3.0 if args is None else float(getattr(args, 'dir_norm_clip', 3.0))
        self.dir_norm_temperature = FD.DIR_NORM_TEMPERATURE
        self.preserve_query_norm = FD.PRESERVE_QUERY_NORM
        self.normalize_target = FD.NORMALIZE_TARGET
        self.ema_decay = 0.99 if args is None else float(getattr(args, 'qes_ema_decay', 0.99))
        self.ref_ema = False if args is None else bool(getattr(args, 'ref_ema', False))
        self.strength_ema = False if args is None else bool(getattr(args, 'strength_ema', False))
        self.use_warmup = False if args is None else bool(getattr(args, 'qes_warmup', False))
        self.warmup_epochs = 0 if args is None else int(getattr(args, 'qes_warmup_epochs', 0))
        self.dir_update_interval = max(
            1, int(1 if args is None else getattr(args, 'dir_update_interval', 1))
        )
        self.dir_token_ratio = 1.0 if args is None else float(getattr(args, 'dir_token_ratio', 1.0))
        self.dir_token_max = 0 if args is None else int(getattr(args, 'dir_token_max', 0))
        # Always measure DIR during training (needed for V/Q/D/F logging and DGR)
        self.log_dir = True

    def set_qes_epoch(self, epoch: int):
        with torch.no_grad():
            self.qes_epoch.fill_(int(epoch))

    def forward(self, x, y):
        bs = x.shape[0]
        cls_tokens = self.cls_token.expand(bs, -1, -1)
        seq = torch.cat([cls_tokens, x, y], dim=1)
        av_dim = x.shape[1] + 1
        apply_qes = self.qes_enabled and (
            (self.training) or ((not self.training) and self.eval_use_qes)
        )
        measure_dir = self.training or apply_qes
        qes_cfg = None
        if measure_dir:
            qes_cfg = {
                'apply_qes': apply_qes,
                'av_dim': av_dim,
                'kappa': self.kappa,
                's_max': self.s_max,
                'beta': self.beta,
                'eps': self.controller_eps,
                'dir_stat_decay': self.dir_stat_decay,
                'dir_norm_eps': self.dir_norm_eps,
                'dir_norm_clip': self.dir_norm_clip,
                'dir_norm_temperature': self.dir_norm_temperature,
                'preserve_query_norm': self.preserve_query_norm,
                'normalize_target': self.normalize_target,
                'ema_decay': self.ema_decay,
                'ref_ema': self.ref_ema,
                'strength_ema': self.strength_ema,
                'use_warmup': self.use_warmup,
                'warmup_epochs': self.warmup_epochs,
                'qes_epoch': int(self.qes_epoch.item()),
                'qes_step': int(self.qes_step.item()),
                'dir_update_interval': self.dir_update_interval,
                'dir_token_ratio': self.dir_token_ratio,
                'dir_token_max': self.dir_token_max,
                'ema_target': self.ema_target,
                'ema_target_inited': self.ema_target_inited,
                'ema_strength': self.ema_strength,
                'ema_strength_inited': self.ema_strength_inited,
                'dir_mean': self.dir_mean,
                'dir_sq_mean': self.dir_sq_mean,
                'dir_stats_inited': self.dir_stats_inited,
                'cache_inited': self.cache_inited,
                'cached_target': self.cached_target,
                'cached_strength': self.cached_strength,
                'cached_strength_raw': self.cached_strength_raw,
                'cached_dir': self.cached_dir,
                'cached_abs_dir': self.cached_abs_dir,
                'cached_dir_controller': self.cached_dir_controller,
                'cached_abs_dir_controller': self.cached_abs_dir_controller,
                'cached_dir_mean': self.cached_dir_mean,
                'cached_dir_std': self.cached_dir_std,
                'cached_alpha': self.cached_alpha,
                'cached_warmup_mult': self.cached_warmup_mult,
                'cached_cos_a': self.cached_cos_a,
                'cached_cos_v': self.cached_cos_v,
                'cached_avg_ka': self.cached_avg_ka,
                'cached_avg_kv': self.cached_avg_kv,
            }
        out_seq, attn_matrix, infos = self.attn(seq, seq, seq, qes_cfg=qes_cfg)
        out = self.FC(out_seq[:, 0])
        return x, y, [out, attn_matrix, infos]


class ScaledDotProductAttention(nn.Module):
    def __init__(self, temperature, attn_dropout=0.1):
        super().__init__()
        self.temperature = temperature
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, q, k, v, mask=None):
        attn = torch.matmul(q / self.temperature, k.transpose(2, 3))
        if mask is not None:
            attn = attn.masked_fill(mask == 0, -1e9)
        attn = self.dropout(F.softmax(attn, dim=-1))
        return torch.matmul(attn, v), attn


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, bias=True, d_k=None, d_v=None, dropout=0.0):
        super().__init__()
        d_model = embed_dim
        n_head = num_heads
        d_k = d_model if d_k is None else d_k
        d_v = d_model if d_v is None else d_v
        self.n_head = n_head
        self.d_k = d_k
        self.d_v = d_v
        self.w_qs = nn.Linear(d_model, n_head * d_k, bias=bias)
        self.w_ks = nn.Linear(d_model, n_head * d_k, bias=bias)
        self.w_vs = nn.Linear(d_model, n_head * d_v, bias=bias)
        self.fc = nn.Linear(n_head * d_v, d_model, bias=bias)
        self.attention = ScaledDotProductAttention(temperature=d_k ** 0.5, attn_dropout=dropout)
        self.dropout = nn.Dropout(dropout)

    def _normalize_dir(self, dir_val, cfg):
        d = dir_val.detach()
        dir_mean = cfg['dir_mean']
        dir_sq_mean = cfg['dir_sq_mean']
        inited = cfg['dir_stats_inited']
        decay = float(cfg['dir_stat_decay'])
        eps = float(cfg['dir_norm_eps'])
        clip = float(cfg['dir_norm_clip'])
        temp = max(float(cfg['dir_norm_temperature']), 1e-6)
        with torch.no_grad():
            if int(inited.item()) == 0:
                d_norm = torch.zeros_like(d)
                hist_mean = d
                hist_std = torch.ones_like(d) * eps
                dir_mean.copy_(d)
                dir_sq_mean.copy_(d * d)
                inited.fill_(1)
            else:
                hist_mean = dir_mean.detach().clone()
                hist_var = torch.clamp(dir_sq_mean.detach() - hist_mean * hist_mean, min=eps * eps)
                hist_std = torch.sqrt(hist_var)
                d_norm = (d - hist_mean) / hist_std
                dir_mean.copy_(decay * dir_mean + (1.0 - decay) * d)
                dir_sq_mean.copy_(decay * dir_sq_mean + (1.0 - decay) * (d * d))
        d_norm = d_norm / temp
        if clip > 0:
            d_norm = torch.clamp(d_norm, min=-clip, max=clip)
        return d_norm, hist_mean, hist_std

    def _subsample(self, x, cfg):
        seq_len = x.shape[1]
        if seq_len <= 1:
            return x
        ratio = float(cfg.get('dir_token_ratio', 1.0))
        max_tok = int(cfg.get('dir_token_max', 0))
        target = seq_len
        if 0.0 < ratio < 1.0:
            target = max(1, int(seq_len * ratio))
        if max_tok > 0:
            target = min(target, max_tok)
        if target >= seq_len:
            return x
        idx = torch.randperm(seq_len, device=x.device)[:target]
        return x.index_select(1, idx)

    def forward(self, q, k, v, mask=None, qes_cfg=None):
        d_k, d_v, n_head = self.d_k, self.d_v, self.n_head
        sz_b, len_q, len_k, len_v = q.size(0), q.size(1), k.size(1), v.size(1)
        qn = self.w_qs(q)
        kn = self.w_ks(k)
        vn = self.w_vs(v)
        infos_dir = None

        if qes_cfg is not None:
            av_dim = int(qes_cfg['av_dim'])
            eps = float(qes_cfg['eps'])
            q_raw = qn[:, 0, :]
            step = int(qes_cfg['qes_step'])
            interval = max(1, int(qes_cfg['dir_update_interval']))
            cache_inited = qes_cfg['cache_inited']
            cache_ready = int(cache_inited.item()) == 1
            should_update = (not cache_ready) or (step % interval == 0)
            dir_per_sample = q_raw.detach().new_zeros((sz_b,))

            if should_update:
                with torch.no_grad():
                    if 1 < av_dim < kn.shape[1]:
                        k_a = kn[:, 1:av_dim, :]
                        k_v = kn[:, av_dim:, :]
                    else:
                        k_a = kn[:, 1:, :]
                        k_v = kn[:, 1:, :]
                    k_a = self._subsample(k_a, qes_cfg)
                    k_v = self._subsample(k_v, qes_cfg)
                    avg_ka_per = torch.mean(k_a, dim=1)
                    avg_kv_per = torch.mean(k_v, dim=1)
                    cos_a_i = F.cosine_similarity(q_raw, avg_ka_per, dim=1)
                    cos_v_i = F.cosine_similarity(q_raw, avg_kv_per, dim=1)
                    dir_per_sample = (cos_a_i - cos_v_i).detach()
                    dir_t = torch.mean(cos_a_i - cos_v_i)
                    avg_ka = torch.mean(avg_ka_per, dim=0)
                    avg_kv = torch.mean(avg_kv_per, dim=0)
                    cos_a = torch.mean(cos_a_i)
                    cos_v = torch.mean(cos_v_i)
                    kappa = float(qes_cfg['kappa'])
                    alpha = (1.0 + torch.tanh(-kappa * dir_t)) / 2.0
                    ka_n = avg_ka / (avg_ka.norm(p=2) + eps)
                    kv_n = avg_kv / (avg_kv.norm(p=2) + eps)
                    target_dir = alpha * ka_n + (1.0 - alpha) * kv_n
                    if bool(qes_cfg['normalize_target']):
                        target_dir = target_dir / (target_dir.norm(p=2) + eps)
                    q_scale = q_raw.norm(p=2, dim=1).mean()
                    target = target_dir * q_scale

                warmup_mult = 1.0
                if bool(qes_cfg['use_warmup']):
                    we = int(qes_cfg['warmup_epochs'])
                    ep = int(qes_cfg['qes_epoch'])
                    if we > 0 and ep < we:
                        warmup_mult = float(ep + 1) / float(max(1, we))

                dir_ctrl, dir_mean_h, dir_std_h = self._normalize_dir(dir_t, qes_cfg)
                abs_eff = torch.relu(dir_ctrl.abs() - max(float(qes_cfg['beta']), 0.0))
                s_max = float(qes_cfg['s_max'])
                strength_raw = s_max * torch.tanh(abs_eff)
                strength_raw = torch.nan_to_num(strength_raw, nan=0.0, posinf=s_max, neginf=0.0)
                strength_raw = torch.clamp(strength_raw * warmup_mult, 0.0, s_max)

                decay = float(qes_cfg['ema_decay'])
                if bool(qes_cfg['ref_ema']):
                    ema_t = qes_cfg['ema_target']
                    ema_ti = qes_cfg['ema_target_inited']
                    with torch.no_grad():
                        if int(ema_ti.item()) == 0:
                            ema_t.copy_(target.detach())
                            ema_ti.fill_(1)
                        else:
                            ema_t.mul_(decay).add_(target.detach() * (1.0 - decay))
                    target_used = ema_t.detach()
                else:
                    target_used = target.detach()

                if bool(qes_cfg['strength_ema']):
                    ema_s = qes_cfg['ema_strength']
                    ema_si = qes_cfg['ema_strength_inited']
                    with torch.no_grad():
                        if int(ema_si.item()) == 0:
                            ema_s.fill_(float(strength_raw.item()))
                            ema_si.fill_(1)
                        else:
                            ema_s.mul_(decay).add_(strength_raw.detach() * (1.0 - decay))
                    strength = ema_s.detach()
                else:
                    strength = strength_raw.detach()
                strength = torch.nan_to_num(strength, nan=0.0, posinf=s_max, neginf=0.0).clamp(0.0, s_max)

                with torch.no_grad():
                    qes_cfg['cached_target'].copy_(target_used)
                    qes_cfg['cached_strength'].fill_(float(strength.item()))
                    qes_cfg['cached_strength_raw'].fill_(float(strength_raw.item()))
                    qes_cfg['cached_dir'].fill_(float(dir_t.item()))
                    qes_cfg['cached_abs_dir'].fill_(float(dir_t.abs().item()))
                    qes_cfg['cached_dir_controller'].fill_(float(dir_ctrl.item()))
                    qes_cfg['cached_abs_dir_controller'].fill_(float(dir_ctrl.abs().item()))
                    qes_cfg['cached_dir_mean'].fill_(float(dir_mean_h.item()))
                    qes_cfg['cached_dir_std'].fill_(float(dir_std_h.item()))
                    qes_cfg['cached_alpha'].fill_(float(alpha.item()))
                    qes_cfg['cached_warmup_mult'].fill_(float(warmup_mult))
                    qes_cfg['cached_cos_a'].fill_(float(cos_a.item()))
                    qes_cfg['cached_cos_v'].fill_(float(cos_v.item()))
                    qes_cfg['cached_avg_ka'].copy_(avg_ka)
                    qes_cfg['cached_avg_kv'].copy_(avg_kv)
                    cache_inited.fill_(1)
            else:
                target_used = qes_cfg['cached_target'].detach()
                strength = qes_cfg['cached_strength'].detach()
                strength_raw = qes_cfg['cached_strength_raw'].detach()
                dir_t = qes_cfg['cached_dir'].detach()
                dir_ctrl = qes_cfg['cached_dir_controller'].detach()
                dir_mean_h = qes_cfg['cached_dir_mean'].detach()
                dir_std_h = qes_cfg['cached_dir_std'].detach()
                alpha = qes_cfg['cached_alpha'].detach()
                warmup_mult = float(qes_cfg['cached_warmup_mult'].item())
                cos_a = qes_cfg['cached_cos_a'].detach()
                cos_v = qes_cfg['cached_cos_v'].detach()
                avg_ka = qes_cfg['cached_avg_ka'].detach()
                avg_kv = qes_cfg['cached_avg_kv'].detach()

            if bool(qes_cfg['apply_qes']):
                qcls = qn[:, 0, :].clone()
                tgt = target_used.to(qcls.device).unsqueeze(0).expand_as(qcls)
                q_corr = (1.0 - strength) * qcls + strength * tgt
                if bool(qes_cfg['preserve_query_norm']):
                    with torch.no_grad():
                        scale = qcls.norm(p=2, dim=1).mean() / (q_corr.norm(p=2, dim=1).mean() + eps)
                    q_corr = q_corr * scale
                qn[:, 0, :] = torch.nan_to_num(q_corr, nan=0.0, posinf=0.0, neginf=0.0)

            infos_dir = {
                'dir': dir_t.detach(),
                'dir_per_sample': dir_per_sample,
                'abs_dir': dir_t.abs().detach(),
                'dir_controller': dir_ctrl.detach(),
                'dir_mean': dir_mean_h.detach(),
                'dir_std': dir_std_h.detach(),
                'cos_a': cos_a.detach(),
                'cos_v': cos_v.detach(),
                'alpha': alpha.detach(),
                'strength_raw': strength_raw.detach(),
                'strength': strength.detach(),
                'warmup_mult': torch.tensor(float(warmup_mult), device=qn.device),
                'dir_updated': torch.tensor(1.0 if should_update else 0.0, device=qn.device),
            }

        q = qn.view(sz_b, len_q, n_head, d_k).transpose(1, 2)
        k = kn.view(sz_b, len_k, n_head, d_k).transpose(1, 2)
        v = vn.view(sz_b, len_v, n_head, d_v).transpose(1, 2)
        if mask is not None:
            mask = mask.unsqueeze(1)
        out, attn = self.attention(q, k, v, mask=mask)
        if self.n_head == 1:
            attn = attn.squeeze(2)
        out = out.transpose(1, 2).contiguous().view(sz_b, len_q, -1)
        out = self.dropout(self.fc(out))
        infos = {'q': qn, 'k': kn, 'v': vn}
        if infos_dir is not None:
            infos.update(infos_dir)
        return out, attn, infos
