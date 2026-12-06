# DIR-Loop

Code for **DIR-Loop**: closed-loop multimodal balancing via a shared Diagnostic Imbalance Ratio (DIR).

- **QES** (Query Equilibrium Steering): forward correction of the class query
- **DGR** / **DGR-S**: backward rebalancing of modality-encoder gradients
- Both corrections reuse one cached pre-intervention DIR (stop-gradient)

This release contains training / evaluation code only (no pretrained weights, no experiment logs).

## Install

```bash
pip install -r requirements.txt
```

Place datasets locally and pass `--data_path` (or the per-dataset list/csv flags).

| Dataset | Expected layout |
|---------|-----------------|
| CREMA-D | `<root>/CREMAD/{train,test}.csv`, `AudioWAV/`, `Image-01-FPS/` |
| Kinetics-Sounds | `<root>/{ks_train,ks_test}_overlap.txt`, `train_spec/`, `test_spec/`, frame dirs |
| CMU-MOSEI | `<root>/mosei_senti_data_noalign.pkl` |

For CREMA-D / Kinetics-Sounds, provide a 4-layer ViT-B/16 init via `--pretrain_path` (ImageNet-21k MIIL crop used in the paper). MOSEI trains from scratch.

## Methods (`--method`)

| Flag | Meaning |
|------|---------|
| `vanilla` | Attention fusion, no correction |
| `qes` | QES only |
| `dgr` | DGR (+ DGR-S by default), QES strength forced to 0 |
| `dirloop` | Full DIR-Loop (QES + DGR) |
| `opm` | OPM† baseline (forward drop + OGM-GE; single GPU) |

Ablations use the same flags, e.g. `--dgr_mode {stack,replace,batch}`, `--dgr_schedule {min,linear,variance}`, `--s_max ...`.

## Paper hyperparameters (Suite A)

**CREMA-D** (SGD, 50 epochs, lr `1e-3`, bs 64):

```bash
python main.py --method dirloop --dataset CREMAD --data_path /path/to/CREMA-D \
  --epochs 50 --batch_size 64 --learning_rate 1e-3 --optimizer sgd \
  --s_max 0.20 --beta 0 --kappa 1.0 \
  --qes_ema_decay 0.95 --ref_ema False --strength_ema True \
  --dir_stat_decay 0.99 --dir_norm_clip 2.0 \
  --alpha_dgr 0.2 --alpha_ps 0.2 --tau_dir 1.0 \
  --dgr_mode stack --dgr_schedule min \
  --pretrain_path /path/to/vit_pretrain.pth --random_seed 0
```

**Kinetics-Sounds** (SGD, 25 epochs, lr `1e-2`, bs 64):

```bash
python main.py --method dirloop --dataset KineticSound --data_path /path/to/ks \
  --epochs 25 --batch_size 64 --learning_rate 1e-2 --optimizer sgd \
  --s_max 0.08 --beta 0 --kappa 0.8 \
  --qes_ema_decay 0.99 --ref_ema True --strength_ema False \
  --dir_update_interval 2 --dir_token_ratio 0.5 --dir_token_max 64 \
  --qes_warmup True --qes_warmup_epochs 1 \
  --alpha_dgr 0.2 --alpha_ps 0.2 --tau_dir 1.0 \
  --dgr_mode stack --dgr_schedule linear \
  --grad_clip_norm 1.0 --use_amp True \
  --pretrain_path /path/to/vit_pretrain_ks.pth --random_seed 0
```

**CMU-MOSEI** Visual+Text (Adam, 12 epochs, lr `3e-4`, bs 32):

```bash
python main.py --method dirloop --dataset MOSEI --use_text \
  --data_path /path/to/CMU-MOSEI \
  --epochs 12 --batch_size 32 --learning_rate 3e-4 --optimizer adam \
  --mosei_max_seq_len_a 50 --mosei_max_seq_len_v 150 \
  --s_max 0.05 --beta 0 --kappa 0.5 \
  --qes_ema_decay 0.99 --ref_ema True --strength_ema False \
  --dir_update_interval 4 --dir_token_ratio 0.25 --dir_token_max 32 \
  --qes_warmup True --qes_warmup_epochs 1 \
  --alpha_dgr 0.2 --alpha_ps 0.2 --tau_dir 1.0 \
  --dgr_mode stack --dgr_schedule min \
  --grad_clip_norm 0.5 --random_seed 0
```

Component ablations: replace `--method dirloop` with `vanilla` / `qes` / `dgr`.

## Perturbation recovery (Suite B)

Append to a `vanilla` or `dirloop` command:

```bash
  --inject_qcls_step 2500 --inject_qcls_lambda 0.3
```

(CREMA-D mid-train ≈ 2500; KS / MOSEI ≈ 3000.) Dynamics are written to `bias_dynamics.tsv`.

## Noise robustness

```bash
python eval_noise.py --ckpt exp/.../ckpt/best.pth --sigma 0.5 --modality audio
```

## Layout

```
main.py              entry
train.py             training step (QES / DGR / OPM / perturbation)
validate.py          accuracy evaluation
eval_noise.py        test-time noise
dirloop/             DGR, OPM†
models/              AttnFusion (DIR+QES), MBT / MOSEI backbones
datasets/            CREMA-D, Kinetics-Sounds, MOSEI
utils/               CLI, defaults
```

QES is disabled at evaluation (`eval_use_qes=False`). DGR acts only during training.
