import json
import os
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from models.mm_transformer import MMTransformerAttn
from train import train
from utils.args import get_arguments
from utils.misc import get_logger, setup_seed, weight_init
from validate import valid
from selection import fit
from datasets.protocol import audit_splits, write_audit


def prepare_exp(args):
    experiment = '%s_%s_%s' % (
        args.method, args.dataset,
        time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime()),
    )
    base = str(getattr(args, 'experiment_root_dir', 'exp') or 'exp')
    root = os.path.join(base, args.dataset, experiment)
    os.makedirs(root, exist_ok=True)
    os.makedirs(os.path.join(root, 'ckpt'), exist_ok=True)
    args.exp_root = root
    with open(os.path.join(root, 'config.json'), 'w') as f:
        json.dump(vars(args), f, indent=2, default=str)
    print('Experiment: %s' % root)
    return root, os.path.join(root, 'ckpt')


def get_loader(args):
    if args.dataset != 'MOSEI':
        audit = audit_splits(args)
        if getattr(args, 'exp_root', ''):
            write_audit(args, audit)
    if args.dataset == 'KineticSound':
        from datasets.kinetics_sounds import KSDataset
        train_ds = KSDataset(args, mode='train')
        test_ds = KSDataset(args, mode='test')
        valid_ds = KSDataset(args, mode='valid')
        n_classes = 31
    elif args.dataset == 'CREMAD':
        from datasets.cremad import CramedDataset
        train_ds = CramedDataset(args, mode='train')
        test_ds = CramedDataset(args, mode='test')
        valid_ds = CramedDataset(args, mode='valid')
        n_classes = 6
    elif args.dataset == 'MOSEI':
        from datasets.mosei import MOSEIDataset
        use_text = getattr(args, 'use_text', False)
        train_ds = MOSEIDataset(args, mode='train', use_text=use_text)
        test_ds = MOSEIDataset(args, mode='test', use_text=use_text)
        valid_ds = MOSEIDataset(args, mode='valid', use_text=use_text)
        n_classes = 3
    else:
        raise ValueError('Unsupported dataset: %s' % args.dataset)
    args.n_classes = n_classes
    kw = {
        'batch_size': args.batch_size,
        'num_workers': int(getattr(args, 'num_workers', 8)),
        'pin_memory': True,
    }
    return (
        n_classes,
        DataLoader(train_ds, shuffle=True, **kw),
        DataLoader(test_ds, shuffle=False, **kw),
        DataLoader(valid_ds, shuffle=False, **kw),
    )


def build_model(args, n_classes, gpu_ids, device):
    model = MMTransformerAttn(args=args, n_classes=n_classes)
    model.apply(weight_init)
    if args.dataset == 'MOSEI':
        print('MOSEI: train from scratch')
    else:
        pretrain = str(getattr(args, 'pretrain_path', '') or '')
        if pretrain and os.path.exists(pretrain):
            state = torch.load(pretrain, map_location='cpu')
            keys = [k for k in list(state.keys()) if k.startswith('bot')]
            for k in keys:
                del state[k]
            target = model.encoder.state_dict()
            # New log-Mel/single-frame token grids differ from legacy positional grids.
            # Reinitialize only mismatched positional embeddings, never arbitrary layers.
            for k in list(state):
                if k in target and state[k].shape != target[k].shape:
                    if 'pos_embed' not in k:
                        raise ValueError(f'Incompatible pretrained tensor {k}: {state[k].shape} vs {target[k].shape}')
                    print(f'Reinitializing positional embedding {k}: {state[k].shape} -> {target[k].shape}')
                    del state[k]
            missing, unexpected = model.encoder.load_state_dict(state, strict=False)
            print('Loaded pretrain from %s (missing=%d unexpected=%d)' % (
                pretrain, len(missing), len(unexpected),
            ))
        else:
            print('No pretrain loaded (set --pretrain_path for CREMA-D / KS ViT init)')
    model.to(device)
    if len(gpu_ids) > 1:
        model = torch.nn.DataParallel(model, device_ids=gpu_ids)
    return model


def main():
    args = get_arguments()
    print(args)
    if str(args.method).lower() == 'opm' and torch.cuda.device_count() != 1:
        raise RuntimeError(
            'OPM† requires exactly one visible GPU (set CUDA_VISIBLE_DEVICES).'
        )
    exp_root, ckpt_path = prepare_exp(args)
    torch.backends.cudnn.benchmark = True
    setup_seed(args.random_seed)
    gpu_ids = list(range(torch.cuda.device_count()))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    n_classes, train_loader, test_loader, valid_loader = get_loader(args)
    model = build_model(args, n_classes, gpu_ids, device)

    if args.optimizer == 'sgd':
        optimizer = optim.SGD(
            model.parameters(), lr=args.learning_rate, momentum=0.9, weight_decay=1e-4,
        )
    else:
        optimizer = optim.Adam(
            model.parameters(), lr=args.learning_rate, betas=(0.9, 0.999), eps=1e-8,
        )
    for g in optimizer.param_groups:
        g['_grad_clip_norm'] = float(getattr(args, 'grad_clip_norm', 0.0))
    amp_enabled = bool(args.use_amp) and device.type == 'cuda'
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(len(train_loader) * 2.5), len(train_loader) * args.epochs,
    )
    train_logger, val_logger = get_logger(exp_root)

    fit(args, model, device, train_loader, valid_loader, test_loader,
        optimizer, scheduler, scaler, train, valid, train_logger, val_logger)


if __name__ == '__main__':
    main()
