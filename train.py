import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from dirloop.dgr import (
    DiagnosticGradientRebalancing,
    per_sample_weights,
    register_per_sample_hooks,
)
from utils import defaults as FD


def get_data(data_dict):
    return data_dict['a'], data_dict['v'], data_dict['label']


def _get_fusion(model):
    m = model.module if hasattr(model, 'module') else model
    return getattr(m, 'fusion_module', None)


def _set_qes_epoch(model, epoch):
    fm = _get_fusion(model)
    if fm is not None and hasattr(fm, 'set_qes_epoch'):
        fm.set_qes_epoch(epoch)


def _bump_qes_step(model):
    fm = _get_fusion(model)
    if fm is None or not hasattr(fm, 'qes_step'):
        return
    with torch.no_grad():
        fm.qes_step.add_(1)


def _collect_grad_norms(model):
    sumsq_a = 0.0
    sumsq_v = 0.0
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        n = name.lower()
        g = p.grad.detach().float()
        gg = float(torch.sum(g * g).item())
        if ('audio' in n) or ('spec' in n) or ('encoder.0' in n):
            sumsq_a += gg
        elif ('visual' in n) or ('image' in n) or ('video' in n) or ('encoder.1' in n):
            sumsq_v += gg
    return sumsq_a ** 0.5, sumsq_v ** 0.5


def _to_float(x, default=0.0):
    if x is None:
        return default
    if torch.is_tensor(x):
        x = x.detach()
        if x.numel() > 1:
            x = x.mean()
        return float(x.item())
    try:
        return float(x)
    except Exception:
        return default


def _append_bias_log(args, epoch, step, global_step, dir_val, gn_a, gn_v, marker=''):
    if not bool(getattr(args, 'log_bias_dynamics', True)) or not getattr(args, 'exp_root', ''):
        return
    path = os.path.join(args.exp_root, 'bias_dynamics.tsv')
    eps = 1e-12
    log_ratio = math.log(max(gn_a, eps) / max(gn_v, eps))
    header = 'epoch\tstep\tglobal_step\tdir\tlog_grad_ratio\tgrad_norm_a\tgrad_norm_v\tmarker\n'
    line = '%d\t%d\t%d\t%.6f\t%.6f\t%.6f\t%.6f\t%s\n' % (
        epoch, step, global_step, _to_float(dir_val), log_ratio, gn_a, gn_v, marker,
    )
    write_header = not os.path.exists(path)
    with open(path, 'a', encoding='utf-8') as f:
        if write_header:
            f.write(header)
        f.write(line)


def _maybe_inject_perturbation(args, model, global_step, last_infos):
    target = int(getattr(args, 'inject_qcls_step', -1))
    if target < 0 or int(global_step) != target:
        return ''
    lam = float(getattr(args, 'inject_qcls_lambda', 0.0))
    if abs(lam) < 1e-12:
        return ''
    fm = _get_fusion(model)
    if fm is None or not hasattr(fm, 'cls_token'):
        return ''
    with torch.no_grad():
        cls = fm.cls_token
        dim = cls.shape[-1]
        cls_norm = float(cls.detach().norm(p=2).item()) + 1e-12
        ka = getattr(fm, 'cached_avg_ka', None)
        kv = getattr(fm, 'cached_avg_kv', None)
        dir_prev = _to_float(last_infos.get('dir', None), 0.0) if isinstance(last_infos, dict) else 0.0
        if ka is None or kv is None or float(ka.norm().item()) < 1e-9:
            return ''
        strong = ka if dir_prev >= 0.0 else kv
        chose = 'a' if dir_prev >= 0.0 else 'v'
        unit = strong.detach().float() / (strong.detach().float().norm(p=2) + 1e-12)
        delta = lam * cls_norm * unit.view(1, 1, dim).to(device=cls.device, dtype=cls.dtype)
        cls.data.add_(delta)
        print('[Perturb] step=%d lam=%.3f strong=%s' % (global_step, lam, chose))
        return 'perturb:strong_key=%s;lam=%.3f' % (chose, lam)


def _optimizer_step(optimizer, scaler, amp_enabled):
    clip = float(optimizer.param_groups[-1].get('_grad_clip_norm', 0.0))
    if amp_enabled and scaler is not None:
        if clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_( 
                [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None],
                clip,
            )
        scaler.step(optimizer)
        scaler.update()
    else:
        if clip > 0:
            torch.nn.utils.clip_grad_norm_(
                [p for g in optimizer.param_groups for p in g['params'] if p.grad is not None],
                clip,
            )
        optimizer.step()
    return True


def train(args, epoch, model, device, dataloader, optimizer, scheduler, logger=None, scaler=None):
    criterion = nn.CrossEntropyLoss()
    model.train()
    total_steps = len(dataloader)
    amp_enabled = bool(getattr(args, 'use_amp', False)) and device.type == 'cuda'
    autocast_device = 'cuda' if device.type == 'cuda' else 'cpu'

    dgr = None
    if bool(getattr(args, 'dgr_enabled', False)):
        dgr = DiagnosticGradientRebalancing(
            alpha=float(args.alpha_dgr),
            tau_dir=float(args.tau_dir),
            schedule_mode=str(args.dgr_schedule),
            clip_min=float(args.w_min),
            clip_max=float(args.w_max),
        )

    _set_qes_epoch(model, epoch)
    last_infos = None
    loss_sum = loss_a_sum = loss_v_sum = 0.0
    log_interval = int(FD.TRAIN_LOG_INTERVAL)

    for step, data in tqdm(enumerate(dataloader), total=total_steps, desc='train'):
        spec, image, label = get_data(data)
        spec = spec.to(device)
        image = image.to(device)
        label = label.to(device)
        global_step = int(epoch) * total_steps + int(step)
        marker = _maybe_inject_perturbation(args, model, global_step, last_infos)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=autocast_device, enabled=amp_enabled):
            output = model(spec.unsqueeze(1).float(), image.float(), label=label, epoch=epoch)
            out = output['out'][0]
            out_a = output['out_a']
            out_v = output['out_v']
            infos = output['out'][2]
            last_infos = {k: (v.detach() if torch.is_tensor(v) else v) for k, v in infos.items()} \
                if isinstance(infos, dict) else None
            loss = criterion(out, label)
            loss_a = criterion(out_a, label)
            loss_v = criterion(out_v, label)

        _bump_qes_step(model)

        if not (torch.isfinite(loss) and torch.isfinite(loss_a) and torch.isfinite(loss_v)):
            print('[Warn] non-finite loss at epoch=%d step=%d; skip' % (epoch, step))
            optimizer.zero_grad(set_to_none=True)
            continue

        dir_signal = None
        if isinstance(infos, dict) and 'dir' in infos:
            dir_signal = infos['dir'].detach() if torch.is_tensor(infos['dir']) else infos['dir']
        if dgr is not None and dir_signal is not None:
            dgr.update_dir_stats(dir_signal)

        # DGR-S hooks (before backward)
        ps_applied = False
        if (
            dgr is not None
            and bool(getattr(args, 'dgr_s_enabled', False))
            and int(epoch) <= int(args.dgr_end_epoch)
            and isinstance(infos, dict)
        ):
            dir_ps = infos.get('dir_per_sample', None)
            token_a = output.get('token_a')
            token_v = output.get('token_v')
            if (
                torch.is_tensor(dir_ps)
                and token_a is not None and token_v is not None
                and token_a.requires_grad and token_v.requires_grad
            ):
                s_t = dgr.schedule_factor(epoch, args.dgr_end_epoch)
                w_a, w_v = per_sample_weights(
                    dir_ps, float(args.alpha_ps), float(args.tau_dir),
                    s_t, float(args.w_min), float(args.w_max),
                )
                if token_a.shape[0] == w_a.shape[0]:
                    register_per_sample_hooks(token_a, token_v, w_a, w_v)
                    ps_applied = True

        total_loss = loss + loss_a + loss_v
        if amp_enabled and scaler is not None:
            scaler.scale(total_loss).backward()
        else:
            total_loss.backward()

        need_norms = (dgr is not None) or bool(getattr(args, 'log_bias_dynamics', True))
        gn_a = gn_v = 0.0
        if need_norms:
            gn_a, gn_v = _collect_grad_norms(model)

        # OPM† paired OGM
        if str(getattr(args, 'method', '')).lower() == 'opm':
            opm_stats = output.get('opm_stats')
            if isinstance(opm_stats, dict):
                from dirloop.opm import apply_ogm_gradients
                apply_ogm_gradients(
                    model, opm_stats.get('coeff_a', 1.0), opm_stats.get('coeff_v', 1.0),
                    use_ge=bool(getattr(args, 'opm_use_ge', True)),
                )

        # Batch-level DGR (skipped in replace mode when DGR-S already applied)
        if dgr is not None and int(epoch) <= int(args.dgr_end_epoch) and dir_signal is not None:
            w_a, w_v = dgr.compute_weights(dir_signal)
            s = dgr.schedule_factor(epoch, args.dgr_end_epoch)
            one = w_a.detach().new_tensor(1.0)
            ss = w_a.detach().new_tensor(s)
            w_a = one + ss * (w_a - one)
            w_v = one + ss * (w_v - one)
            mode = str(getattr(args, 'dgr_mode', 'stack'))
            apply_batch = (mode in ('stack', 'batch')) or (mode == 'replace' and not ps_applied)
            if apply_batch:
                dgr.modulate_gradients(model, w_a, w_v)

        _append_bias_log(args, epoch, step, global_step, dir_signal, gn_a, gn_v, marker)

        if log_interval > 0 and (step % log_interval == 0 or step == total_steps - 1):
            print(
                'epoch: %d, iter %d, loss: %.2f, loss_a: %.2f, loss_v: %.2f'
                % (epoch, step, loss.item(), loss_a.item(), loss_v.item())
            )

        _optimizer_step(optimizer, scaler, amp_enabled)
        scheduler.step()
        loss_sum += loss.item()
        loss_a_sum += loss_a.item()
        loss_v_sum += loss_v.item()

    n = max(len(dataloader), 1)
    if logger is not None:
        logger.log({
            'epoch': epoch,
            'loss': loss_sum / n,
            'lr': optimizer.param_groups[-1]['lr'],
        })
    if last_infos is not None and 'dir' in last_infos and getattr(args, 'exp_root', ''):
        with open(os.path.join(args.exp_root, 'DIR.txt'), 'a') as f:
            f.write('%.6f\n' % _to_float(last_infos['dir']))
    return loss_sum / n, loss_a_sum / n, loss_v_sum / n
