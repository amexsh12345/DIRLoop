import argparse

from . import defaults as FD


def _str2bool(v):
    if isinstance(v, bool):
        return v
    s = str(v).strip().lower()
    if s in ('1', 'true', 't', 'yes', 'y', 'on'):
        return True
    if s in ('0', 'false', 'f', 'no', 'n', 'off'):
        return False
    raise argparse.ArgumentTypeError(f'Invalid boolean value: {v}')


def get_arguments():
    p = argparse.ArgumentParser(description='DIR-Loop')

    # ---- method ----
    p.add_argument(
        '--method', default='dirloop', type=str,
        choices=['vanilla', 'qes', 'dgr', 'dirloop', 'opm'],
        help='vanilla | qes | dgr | dirloop | opm (OPM† baseline)',
    )

    # ---- data ----
    p.add_argument('--dataset', default='CREMAD', type=str,
                   choices=['CREMAD', 'KineticSound', 'MOSEI'])
    p.add_argument('--data_path', default='', type=str)
    p.add_argument('--use_text', action='store_true',
                   help='MOSEI: use Visual+Text (paper default for MOSEI)')
    p.add_argument('--mosei_max_seq_len_a', default=0, type=int)
    p.add_argument('--mosei_max_seq_len_v', default=0, type=int)
    p.add_argument('--cremad_train_csv', default='', type=str)
    p.add_argument('--cremad_valid_csv', default='', type=str)
    p.add_argument('--cremad_test_csv', default='', type=str)
    p.add_argument('--ks_train_list', default='', type=str)
    p.add_argument('--ks_valid_list', default='', type=str)
    p.add_argument('--ks_test_list', default='', type=str)
    p.add_argument('--ks_valid_from_train', default=True, type=_str2bool, nargs='?', const=True,
                   help='Validation uses original training media; False is rejected.')
    p.add_argument('--ks_train_audio_root', default='', type=str, help='Raw training WAV root; defaults to <data_path>/train_audio')
    p.add_argument('--ks_test_audio_root', default='', type=str, help='Raw test WAV root; defaults to <data_path>/test_audio')

    # ---- training ----
    p.add_argument('--epochs', default=50, type=int)
    p.add_argument('--batch_size', default=64, type=int)
    p.add_argument('--learning_rate', default=1e-3, type=float)
    p.add_argument('--optimizer', default='sgd', type=str, choices=['sgd', 'adam'])
    p.add_argument('--random_seed', default=0, type=int)
    p.add_argument('--grad_clip_norm', default=0.0, type=float)
    p.add_argument('--use_amp', default=False, type=_str2bool, nargs='?', const=True)
    p.add_argument('--num_workers', default=8, type=int)
    p.add_argument('--gpu_ids', default='0', type=str)
    p.add_argument('--experiment_root_dir', default='exp', type=str)
    p.add_argument('--evaluate_test', action='store_true',
                   help='Evaluate test once after validation selection. Enable only after hyperparameters are frozen.')
    p.add_argument('--pretrain_path', default='', type=str,
                   help='Optional ViT checkpoint for CREMA-D / Kinetics-Sounds')

    # ---- QES (forward) ----
    p.add_argument('--s_max', default=0.20, type=float, help='QES max strength')
    p.add_argument('--beta', default=0.0, type=float, help='QES no-correction threshold')
    p.add_argument('--kappa', default=1.0, type=float, help='DIR→α sensitivity')
    p.add_argument('--qes_ema_decay', default=0.95, type=float)
    p.add_argument('--ref_ema', default=False, type=_str2bool, nargs='?', const=True,
                   help='EMA on QES reference u')
    p.add_argument('--strength_ema', default=True, type=_str2bool, nargs='?', const=True,
                   help='EMA on QES strength s')
    p.add_argument('--dir_stat_decay', default=0.99, type=float)
    p.add_argument('--dir_norm_clip', default=3.0, type=float)
    p.add_argument('--dir_update_interval', default=1, type=int)
    p.add_argument('--dir_token_ratio', default=1.0, type=float)
    p.add_argument('--dir_token_max', default=0, type=int)
    p.add_argument('--qes_warmup', default=False, type=_str2bool, nargs='?', const=True)
    p.add_argument('--qes_warmup_epochs', default=0, type=int)

    # ---- DGR (backward) ----
    p.add_argument('--alpha_dgr', default=0.2, type=float)
    p.add_argument('--alpha_ps', default=0.2, type=float)
    p.add_argument('--tau_dir', default=1.0, type=float)
    p.add_argument('--dgr_mode', default='stack', type=str, choices=['stack', 'replace', 'batch'])
    p.add_argument('--dgr_schedule', default='min', type=str,
                   choices=['linear', 'variance', 'min'])
    p.add_argument('--dgr_end_epoch', default=-1, type=int,
                   help='Schedule end epoch; <0 uses --epochs')
    p.add_argument('--w_min', default=0.8, type=float)
    p.add_argument('--w_max', default=1.2, type=float)

    # ---- OPM† ----
    p.add_argument('--opm_q_base', default=0.5, type=float)
    p.add_argument('--opm_lambda', default=0.5, type=float)
    p.add_argument('--opm_p_exe', default=0.7, type=float)
    p.add_argument('--opm_alpha', default=0.3, type=float)
    p.add_argument('--opm_start_epoch', default=6, type=int)
    p.add_argument('--opm_use_ge', default=True, type=_str2bool, nargs='?', const=True)

    # ---- diagnostics / Suite B ----
    p.add_argument('--log_bias_dynamics', default=True, type=_str2bool, nargs='?', const=True)
    p.add_argument('--inject_qcls_step', default=-1, type=int)
    p.add_argument('--inject_qcls_lambda', default=0.0, type=float)

    args = p.parse_args()
    _apply_method(args)
    _inject_frozen(args)
    return args


def _apply_method(args):
    """Map --method to QES / DGR switches."""
    m = args.method
    if m == 'vanilla':
        args.qes_enabled = False
        args.dgr_enabled = False
        args.dgr_s_enabled = False
    elif m == 'qes':
        args.qes_enabled = True
        args.dgr_enabled = False
        args.dgr_s_enabled = False
    elif m == 'dgr':
        # DGR-only: keep DIR computation, set s_max=0 so QES is identity
        args.qes_enabled = True
        args.s_max = 0.0
        args.dgr_enabled = True
        args.dgr_s_enabled = args.dgr_mode != 'batch'
    elif m == 'dirloop':
        args.qes_enabled = True
        args.dgr_enabled = True
        args.dgr_s_enabled = args.dgr_mode != 'batch'
    elif m == 'opm':
        args.qes_enabled = False
        args.dgr_enabled = False
        args.dgr_s_enabled = False
    if args.dgr_end_epoch < 0:
        args.dgr_end_epoch = args.epochs


def _inject_frozen(args):
    args.input_protocol = 'paper-logmel-singleframe-v1'
    args.selection_split = 'valid'
    args.fusion_method = 'attention'
    args.edim = FD.EMBED_DIM
    args.depth = FD.DEPTH
    args.multi_depth = FD.MULTI_DEPTH
    args.fps = FD.FPS
    args.use_video_frames = FD.USE_VIDEO_FRAMES
    args.text_dim = FD.TEXT_DIM
    args.mosei_n_classes = 3
    args.eval_use_qes = False  # paper: QES off at test time
