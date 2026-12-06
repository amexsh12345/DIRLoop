import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm


def get_data(data_dict):
    return data_dict['a'], data_dict['v'], data_dict['label']


def valid(args, model, device, dataloader, epoch, logger):
    softmax = nn.Softmax(dim=1)
    criterion = nn.CrossEntropyLoss()
    amp_enabled = bool(getattr(args, 'use_amp', False)) and device.type == 'cuda'
    n_classes = args.n_classes
    modality_a = 'Text' if (args.dataset == 'MOSEI' and getattr(args, 'use_text', False)) else 'Audio'

    model.eval()
    num = [0.0] * n_classes
    acc = [0.0] * n_classes
    acc_a = [0.0] * n_classes
    acc_v = [0.0] * n_classes
    loss_sum = 0.0

    with torch.no_grad():
        for data in tqdm(dataloader, desc='eval'):
            spec, image, label = get_data(data)
            spec = spec.to(device)
            image = image.to(device)
            label = label.to(device)
            with torch.autocast(device_type='cuda' if device.type == 'cuda' else 'cpu', enabled=amp_enabled):
                output = model(spec.unsqueeze(1).float(), image.float())
                out = output['out']
                if isinstance(out, list):
                    out = out[0]
                loss_sum += criterion(out, label).item()
            pred = softmax(out)
            pred_a = softmax(output['out_a'])
            pred_v = softmax(output['out_v'])
            for i in range(image.shape[0]):
                y = int(label[i].cpu())
                num[y] += 1.0
                if y == int(np.argmax(pred[i].cpu().numpy())):
                    acc[y] += 1.0
                if y == int(np.argmax(pred_a[i].cpu().numpy())):
                    acc_a[y] += 1.0
                if y == int(np.argmax(pred_v[i].cpu().numpy())):
                    acc_v[y] += 1.0

    total = max(sum(num), 1.0)
    mean_acc = sum(acc) / total
    if logger is not None:
        logger.log({'epoch': epoch, 'loss': loss_sum / max(len(dataloader), 1), 'acc': mean_acc})
    print('%s Acc: %.3f, Visual Acc: %.3f' % (modality_a, sum(acc_a) / total, sum(acc_v) / total))
    return mean_acc, sum(acc_a) / total, sum(acc_v) / total
