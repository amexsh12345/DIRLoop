"""OPM† baseline (Wei et al., TPAMI 2024), adapted to attention fusion."""

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class OPMOGMController(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.q_base = float(getattr(args, 'opm_q_base', 0.5))
        self.lam = float(getattr(args, 'opm_lambda', 0.5))
        self.p_exe = float(getattr(args, 'opm_p_exe', 0.7))
        self.ogm_alpha = float(getattr(args, 'opm_alpha', 0.3))
        self.start_epoch = int(getattr(args, 'opm_start_epoch', 6))
        self.eps = float(getattr(args, 'opm_eps', 1e-8))

    def active(self, epoch: int) -> bool:
        return int(epoch) >= self.start_epoch

    def compute_statistics(self, logits_a, logits_v, labels) -> Dict[str, torch.Tensor]:
        labels = labels.long()
        probs_a = F.softmax(logits_a.detach().float(), dim=-1)
        probs_v = F.softmax(logits_v.detach().float(), dim=-1)
        score_a = probs_a.gather(1, labels.view(-1, 1)).sum().clamp_min(self.eps)
        score_v = probs_v.gather(1, labels.view(-1, 1)).sum().clamp_min(self.eps)
        rho_a = score_a / score_v
        rho_v = score_v / score_a
        imb_a = torch.tanh(torch.relu(rho_a - 1.0))
        imb_v = torch.tanh(torch.relu(rho_v - 1.0))
        zero = score_a.new_zeros(())
        one = score_a.new_ones(())
        q_a = torch.where(rho_a > 1.0, self.q_base * (1.0 + self.lam * imb_a), zero).clamp(0.0, 1.0)
        q_v = torch.where(rho_v > 1.0, self.q_base * (1.0 + self.lam * imb_v), zero).clamp(0.0, 1.0)
        coeff_a = torch.where(rho_a > 1.0, one - self.ogm_alpha * imb_a, one).clamp(0.0, 1.0)
        coeff_v = torch.where(rho_v > 1.0, one - self.ogm_alpha * imb_v, one).clamp(0.0, 1.0)
        return {
            'score_a': score_a, 'score_v': score_v,
            'rho_a': rho_a, 'rho_v': rho_v,
            'q_a': q_a, 'q_v': q_v,
            'coeff_a': coeff_a, 'coeff_v': coeff_v,
        }

    def apply_opm(self, token_a, token_v, stats) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        batch_size = token_a.shape[0]
        device = token_a.device
        dtype = token_a.dtype
        out_stats = dict(stats)
        execute = torch.rand((), device=device) < self.p_exe
        if not bool(execute.item()):
            out_stats.update({
                'drop_executed': token_a.new_zeros(()),
                'drop_fraction_a': token_a.new_zeros(()),
                'drop_fraction_v': token_a.new_zeros(()),
            })
            return token_a, token_v, out_stats
        q_a = float(stats['q_a'].item())
        q_v = float(stats['q_v'].item())
        keep_a = torch.bernoulli(torch.full((batch_size, 1, 1), 1.0 - q_a, device=device)).to(dtype)
        keep_v = torch.bernoulli(torch.full((batch_size, 1, 1), 1.0 - q_v, device=device)).to(dtype)
        both = (keep_a == 0) & (keep_v == 0)
        if bool(both.any().item()):
            if float(stats['score_a'].item()) <= float(stats['score_v'].item()):
                keep_a = torch.where(both, torch.ones_like(keep_a), keep_a)
            else:
                keep_v = torch.where(both, torch.ones_like(keep_v), keep_v)
        dim_a = float(token_a.shape[1] * token_a.shape[2])
        dim_v = float(token_v.shape[1] * token_v.shape[2])
        theta = (dim_a * q_a + dim_v * q_v) / max(dim_a + dim_v, 1.0)
        scale = (1.0 - theta)
        scale = (1.0 / max(scale, 1e-5))
        scale_t = token_a.new_tensor(scale)
        token_a = token_a * keep_a * scale_t
        token_v = token_v * keep_v * scale_t
        out_stats.update({
            'drop_executed': token_a.new_ones(()),
            'drop_fraction_a': 1.0 - keep_a.float().mean(),
            'drop_fraction_v': 1.0 - keep_v.float().mean(),
        })
        return token_a, token_v, out_stats


def _modality_for_parameter(name: str):
    n = name.lower()
    if ('audio' in n) or ('spec' in n) or ('encoder.0' in n):
        return 'a'
    if ('visual' in n) or ('image' in n) or ('video' in n) or ('encoder.1' in n):
        return 'v'
    return None


@torch.no_grad()
def apply_ogm_gradients(model, coeff_a, coeff_v, use_ge=True):
    if torch.is_tensor(coeff_a):
        coeff_a = float(coeff_a.detach().float().mean().item())
    if torch.is_tensor(coeff_v):
        coeff_v = float(coeff_v.detach().float().mean().item())
    for name, parameter in model.named_parameters():
        if parameter.grad is None:
            continue
        modality = _modality_for_parameter(name)
        if modality is None:
            continue
        grad = parameter.grad
        coefficient = coeff_a if modality == 'a' else coeff_v
        noise_std = float(grad.detach().float().std(unbiased=False).item()) if grad.numel() > 1 else 0.0
        grad.mul_(coefficient)
        if use_ge and grad.ndim > 1 and noise_std > 0.0:
            grad.add_(torch.zeros_like(grad).normal_(0.0, noise_std + 1e-8))
