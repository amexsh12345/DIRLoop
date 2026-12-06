"""Validation-only checkpoint selection, followed by one final test evaluation."""
import json
import math
from pathlib import Path

import torch


def fit(args, model, device, train_loader, valid_loader, test_loader,
        optimizer, scheduler, scaler, train_fn, evaluate, train_logger, val_logger):
    if args.epochs < 1:
        raise ValueError('At least one training epoch is required.')
    best_acc, best_epoch = -math.inf, None
    checkpoint = Path(args.exp_root)/'ckpt/best.pth'
    for epoch in range(args.epochs):
        train_fn(args, epoch, model, device, train_loader, optimizer, scheduler,
                 logger=train_logger, scaler=scaler)
        acc, _, _ = evaluate(args, model, device, valid_loader, epoch, val_logger)
        if not math.isfinite(float(acc)):
            raise ValueError('Nonfinite validation accuracy; no checkpoint may be selected.')
        print(f'Epoch {epoch}: validation ACC={acc:.6f}, previous best={best_acc:.6f}')
        if acc > best_acc:
            best_acc, best_epoch = float(acc), epoch
            torch.save({'saved_epoch': epoch, 'method': args.method,
                        'selection_split': 'valid', 'selection_metric': 'accuracy',
                        'valid_acc': best_acc, 'acc': best_acc,
                        'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                        'scheduler': scheduler.state_dict()}, checkpoint)
            checkpoint.with_name('best.txt').write_text(f'epoch {epoch}, valid_acc {best_acc:.8f}\n')
    selected = torch.load(checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(selected['model'])
    summary = {'selected_epoch': best_epoch, 'selection_split': 'valid', 'valid_acc': best_acc}
    Path(args.exp_root, 'validation_summary.json').write_text(json.dumps(summary, indent=2))
    if not getattr(args, 'evaluate_test', False):
        print('Test evaluation disabled during configuration search. Select hyperparameters using validation_summary.json only.')
        return summary
    # There is no test metric inside the epoch loop or checkpoint selection branch.
    test_acc, test_a, test_v = evaluate(args, model, device, test_loader, best_epoch, None)
    result = {'selected_epoch': best_epoch, 'selection_split': 'valid',
              'valid_acc': best_acc, 'test_acc': float(test_acc),
              'test_acc_a': float(test_a), 'test_acc_v': float(test_v)}
    Path(args.exp_root, 'final_test.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result
