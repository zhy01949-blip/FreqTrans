import argparse
from typing import List


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def parse_list(arg):
    """
    Parse comma-separated string into list of ints
    Example: --dim 4,8,16,32
    """
    return list(map(int, arg.split(',')))


def get_config():
    parser = argparse.ArgumentParser(
        description="Training configuration for HoVerTrans / FreqTrans / FABRF-Net"
    )

    # ===============================
    # Basic Settings
    # ===============================
    basic = parser.add_argument_group("Basic Settings")
    basic.add_argument('--data_path', type=str, required=True, help="Path to dataset root")
    basic.add_argument('--csv_path', type=str, default=None, help="CSV file for labels")
    basic.add_argument('--model_name', type=str, default='hovertrans')
    basic.add_argument('--model_path', type=str, default='./weight')
    basic.add_argument('--writer_comment', type=str, default='exp')
    basic.add_argument('--save_model', type=str2bool, default=True)

    # ===============================
    # Training Parameters
    # ===============================
    train = parser.add_argument_group("Training Parameters")
    train.add_argument('--img_size', type=int, default=256)
    train.add_argument('--batch_size', type=int, default=32)
    train.add_argument('--class_num', type=int, default=2)
    train.add_argument('--fold', type=int, default=5)
    train.add_argument('--epochs', type=int, default=250)
    train.add_argument('--log_step', type=int, default=10)
    train.add_argument('--lr', type=float, default=1e-4)

    # ===============================
    # Model Hyperparameters
    # ===============================
    model = parser.add_argument_group("Model Hyperparameters")
    model.add_argument('--patch_size', type=parse_list, default=[2, 2, 2, 2],
                       help="Comma-separated list, e.g. 2,2,2,2")
    model.add_argument('--hover_size', type=parse_list, default=[2, 2, 2, 2])
    model.add_argument('--dim', type=parse_list, default=[4, 8, 16, 32])
    model.add_argument('--depth', type=parse_list, default=[2, 4, 4, 2])
    model.add_argument('--num_heads', type=parse_list, default=[2, 4, 8, 16])
    model.add_argument('--num_inner_head', type=parse_list, default=[2, 4, 8, 16])

    # ===============================
    # Optimization Settings
    # ===============================
    optim = parser.add_argument_group("Optimization")
    optim.add_argument('--loss_function', type=str, default='CE')
    optim.add_argument('--optimizer', type=str, default='AdamW',
                       choices=['SGD', 'Adam', 'AdamW'])
    optim.add_argument('--scheduler', type=str, default='cosine',
                       choices=['cosine', 'step'])
    optim.add_argument('--warmup_epochs', type=int, default=10)
    optim.add_argument('--warmup_decay', type=float, default=0.01)
    optim.add_argument('--min_lr', type=float, default=1e-6)
    optim.add_argument('--step', type=int, default=5)

    args = parser.parse_args()

    # ===============================
    # Safety Checks
    # ===============================
    assert len(args.patch_size) == 4
    assert len(args.hover_size) == 4
    assert len(args.dim) == 4
    assert len(args.depth) == 4

    return args
