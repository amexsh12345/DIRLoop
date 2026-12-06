"""Test-time single-modality Gaussian noise evaluation."""

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from main import build_model, get_loader
from utils.args import get_arguments
from utils.misc import setup_seed
from validate import get_data


def _add_noise(x, sigma):
    if sigma <= 0:
        return x
    # per-sample std over all dims except batch
    dims = tuple(range(1, x.dim()))
    std = x.float().std(dim=dims, keepdim=True).clamp_min(1e-8)
    eps = torch.randn_like(x.float())
    return x + (sigma * std * eps).to(x.dtype)


@torch.no_grad()
def eval_with_noise(args, model, device, dataloader, sigma, modality):
    import numpy as np
    import torch.nn as nn
    from tqdm import tqdm

    softmax = nn.Softmax(dim=1)
    model.eval()
    n_classes = args.n_classes
    num = [0.0] * n_classes
    acc = [0.0] * n_classes
    for data in tqdm(dataloader, desc='noise-%s-%.2f' % (modality, sigma)):
        spec, image, label = get_data(data)
        spec = spec.to(device)
        image = image.to(device)
        label = label.to(device)
        if modality in ('a', 'audio', 'text'):
            spec = _add_noise(spec, sigma)
        if modality in ('v', 'visual'):
            image = _add_noise(image, sigma)
        out = model(spec.unsqueeze(1).float(), image.float())['out']
        if isinstance(out, list):
            out = out[0]
        pred = softmax(out)
        for i in range(image.shape[0]):
            y = int(label[i].cpu())
            num[y] += 1.0
            if y == int(np.argmax(pred[i].cpu().numpy())):
                acc[y] += 1.0
    return sum(acc) / max(sum(num), 1.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--ckpt', required=True, type=str)
    p.add_argument('--config', default='', type=str, help='config.json next to ckpt if omitted')
    p.add_argument('--sigma', default=0.5, type=float)
    p.add_argument('--modality', default='audio', type=str, choices=['audio', 'visual', 'text'])
    p.add_argument('--data_path', default='', type=str)
    cli, _ = p.parse_known_args()

    cfg_path = cli.config or os.path.join(os.path.dirname(cli.ckpt), '..', 'config.json')
    cfg_path = os.path.normpath(cfg_path)
    with open(cfg_path) as f:
        cfg = json.load(f)
    if cfg.get('input_protocol') != 'paper-logmel-singleframe-v1':
        raise ValueError('Checkpoint config predates the verified log-Mel/single-frame protocol. Do not relabel legacy checkpoints as paper-protocol results.')

    # Rebuild args via a temporary argv from saved config keys that get_arguments knows
    import sys
    argv = []
    for k, v in cfg.items():
        if k in ('exp_root', 'n_classes', 'qes_enabled', 'dgr_enabled', 'dgr_s_enabled',
                 'eval_use_qes', 'fusion_method', 'edim', 'depth', 'multi_depth',
                 'fps', 'use_video_frames', 'text_dim', 'mosei_n_classes',
                 'input_protocol', 'selection_split'):
            continue
        if isinstance(v, bool):
            if k in ('use_text', 'evaluate_test'):
                if v:
                    argv.append('--' + k)
            else:
                argv.extend(['--' + k, 'True' if v else 'False'])
        elif v is None or v == '':
            continue
        else:
            argv.extend(['--' + k, str(v)])
    if cli.data_path:
        argv.extend(['--data_path', cli.data_path])
    old = sys.argv
    sys.argv = [old[0]] + argv
    try:
        args = get_arguments()
    finally:
        sys.argv = old

    setup_seed(int(getattr(args, 'random_seed', 0)))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    n_classes, _, test_loader, _ = get_loader(args)
    model = build_model(args, n_classes, [0], device)
    state = torch.load(cli.ckpt, map_location=device)
    model.load_state_dict(state['model'])
    mod = 'text' if (cli.modality == 'audio' and args.dataset == 'MOSEI' and args.use_text) else cli.modality
    acc = eval_with_noise(args, model, device, test_loader, cli.sigma, mod)
    print('noise modality=%s sigma=%.2f acc=%.4f' % (mod, cli.sigma, acc))


if __name__ == '__main__':
    main()
