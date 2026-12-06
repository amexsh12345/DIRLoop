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
| CREMA-D | `<root>/CREMAD/{train,valid,test}.csv`, `AudioWAV/`, `Image-01-FPS/` |
| Kinetics-Sounds | Three disjoint lists, raw `train_audio/` and `test_audio/` WAV files, frame dirs |
| CMU-MOSEI | `<root>/mosei_senti_data_noalign.pkl` |

For CREMA-D / Kinetics-Sounds, provide a 4-layer ViT-B/16 init via `--pretrain_path` (ImageNet-21k MIIL crop used in the paper). MOSEI trains from scratch.

## Corrected data and evaluation protocol (2026-12-06)

Earlier code used the test loader to choose checkpoints and silently reused test
lists as validation lists. It also used non-Mel STFT features / cached KS features
and three frames. This release corrects those paths to follow the manuscript.
It does not certify or reproduce previously reported numerical results. Existing
experiments require provenance review or new training with the corrected protocol.

Training chooses `best.pth` solely by validation accuracy. `val.log` and
`validation_summary.json` contain validation metrics. Test is disabled by default
during hyperparameter search; compare candidate configurations using validation
metrics only. After freezing the configuration, either add `--evaluate_test` for
one test evaluation after reloading the validation-selected checkpoint, or run
`eval_noise.py --ckpt .../ckpt/best.pth --sigma 0` on the selected checkpoint.
The optional in-training final evaluation writes `final_test.json` separately.
Do not use these final test results to change hyperparameters.

CREMA-D and KS require disjoint train/valid/test sample IDs. Missing validation,
duplicate IDs, and overlap are errors, never reasons to reuse test. No samples are
silently dropped for missing media. The input list hashes and sizes are recorded
in `split_audit.json`. These checks enforce clip identity, not speaker-disjoint
splitting. MOSEI continues to use the explicit released `train`, `valid`, `test`
pickle keys; no validation fallback is used.

To reserve a class-stratified 10% of original training data with split seed 2027
while preserving original test membership:

```bash
python prepare_splits.py --dataset CREMAD \
  --train /path/to/CREMA-D/CREMAD/train.csv \
  --test /path/to/CREMA-D/CREMAD/test.csv --out protocol_splits/cremad_2027
python prepare_splits.py --dataset KineticSound \
  --train /path/to/ks/ks_train_overlap.txt \
  --test /path/to/ks/ks_test_overlap.txt --out protocol_splits/ks_2027
```

Append these flags to the training examples below; **both** train and validation
must point to the newly generated lists, not the unsplit original training list:

```bash
# CREMA-D
--cremad_train_csv protocol_splits/cremad_2027/train.csv \
--cremad_valid_csv protocol_splits/cremad_2027/valid.csv \
--cremad_test_csv protocol_splits/cremad_2027/test.csv
# Kinetics-Sounds
--ks_train_list protocol_splits/ks_2027/ks_train_overlap.txt \
--ks_valid_list protocol_splits/ks_2027/ks_valid_overlap.txt \
--ks_test_list protocol_splits/ks_2027/ks_test_overlap.txt \
--ks_train_audio_root /path/to/raw_training_wavs \
--ks_test_audio_root /path/to/raw_test_wavs
```

Do not regenerate splits for each training seed or hyperparameter candidate. If
the actual paper split manifests exist, use those instead of generating new ones.
KS validation clips use original training WAVs and training frame directories.

Both audio loaders now compute 64-bin log-Mel from raw WAV with a 25 ms Hann
window and 10 ms hop. The fully specified implementation uses 16 kHz mono,
400-sample windows, 160-sample hops, 512-point FFT, power Mel spectrum with Slaney
filters, centered constant padding, and natural log with a 1e-7 floor. The paper
does not specify all of these implementation choices. They are explicit choices
of this corrected release, not a claim about historical experiments. For batching,
CREMA-D is truncated/zero-padded to 3 s (301 x 64); KS to 10 s (1001 x 64).
Features are returned as `[time, mel]`, then transposed inside the backbone.
Old `train_spec`/`test_spec` NPY files are rejected rather than relabeled as Mel.

CREMA-D always uses the first image in natural filename order. KS samples exactly
one frame at random during training, with random crop and flip. Validation/test
use one seeded random frame fixed per clip and run seed, with deterministic resize.
Each video input is `[3, 1, 224, 224]`. Audio/video positional embeddings match
these new token grids. When loading initialization weights, mismatched positional
embeddings are explicitly reinitialized and logged; other tensor shape mismatches
raise errors. Old result checkpoints are not interchangeable with this protocol.
Noise evaluation requires the new `input_protocol` tag in the saved config.

Regression checks (synthetic media; no full dataset or GPU training):

```bash
python -m pytest tests/test_paper_protocol.py -q
```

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
