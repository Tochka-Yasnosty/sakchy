import inspect
import math

import lightning.pytorch as pl
from lightly.utils.lars import LARS

from pyutils.parser import str2bool


LEGACY_TRAINER_KEYS = {
    "amp_backend",
    "amp_level",
    "auto_select_gpus",
    "automatic_optimization",
    "checkpoint_callback",
    "distributed_backend",
    "flush_logs_every_n_steps",
    "gpus",
    "log_gpu_memory",
    "num_processes",
    "progress_bar_refresh_rate",
    "reload_dataloaders_every_epoch",
    "replace_sampler_ddp",
    "resume_from_checkpoint",
    "terminate_on_nan",
    "truncated_bptt_steps",
    "weights_save_path",
    "weights_summary",
}


def add_trainer_args(parser):
    parser.add_argument("--accelerator", default=None, type=str)
    parser.add_argument("--strategy", default="auto", type=str)
    parser.add_argument("--devices", default=None)
    parser.add_argument("--gpus", default=None, type=int)
    parser.add_argument("--num_nodes", default=1, type=int)
    parser.add_argument("--precision", default="32-true")
    parser.add_argument("--max_epochs", default=100, type=int)
    parser.add_argument("--min_epochs", default=None, type=int)
    parser.add_argument("--max_steps", default=-1, type=int)
    parser.add_argument("--min_steps", default=None, type=int)
    parser.add_argument("--max_time", default=None)
    parser.add_argument("--limit_train_batches", default=1.0, type=float)
    parser.add_argument("--limit_val_batches", default=1.0, type=float)
    parser.add_argument("--limit_test_batches", default=1.0, type=float)
    parser.add_argument("--limit_predict_batches", default=1.0, type=float)
    parser.add_argument("--val_check_interval", default=1.0, type=float)
    parser.add_argument("--check_val_every_n_epoch", default=1, type=int)
    parser.add_argument("--num_sanity_val_steps", default=2, type=int)
    parser.add_argument("--log_every_n_steps", default=50, type=int)
    parser.add_argument("--accumulate_grad_batches", default=1, type=int)
    parser.add_argument("--gradient_clip_val", default=0.0, type=float)
    parser.add_argument("--gradient_clip_algorithm", default=None, type=str)
    parser.add_argument("--deterministic", default=None, type=str2bool, nargs="?", const=True)
    parser.add_argument("--benchmark", default=None, type=str2bool, nargs="?", const=True)
    parser.add_argument("--fast_dev_run", default=False, type=str2bool, nargs="?", const=True)
    parser.add_argument("--overfit_batches", default=0.0, type=float)
    parser.add_argument("--enable_checkpointing", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--enable_progress_bar", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--enable_model_summary", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--logger", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--default_root_dir", default=None, type=str)
    parser.add_argument("--profiler", default=None)
    parser.add_argument("--detect_anomaly", default=False, type=str2bool, nargs="?", const=True)
    parser.add_argument("--inference_mode", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--reload_dataloaders_every_n_epochs", default=0, type=int)
    parser.add_argument("--plugins", default=None)
    parser.add_argument("--sync_batchnorm", default=False, type=str2bool, nargs="?", const=True)
    parser.add_argument("--use_distributed_sampler", default=True, type=str2bool, nargs="?", const=True)
    parser.add_argument("--resume_from_checkpoint", default=None, type=str)
    return parser


def trainer_kwargs(args, **overrides):
    values = vars(args).copy()
    values.update(overrides)

    if values.get("gpus") is not None:
        gpus = int(values["gpus"])
        values["accelerator"] = "gpu" if gpus > 0 else "cpu"
        values["devices"] = gpus if gpus > 0 else 1

    if values.get("accelerator") is None:
        values["accelerator"] = "auto"
    if values.get("devices") is None:
        values["devices"] = "auto"

    allowed = set(inspect.signature(pl.Trainer).parameters)
    return {
        key: value
        for key, value in values.items()
        if key in allowed and key not in LEGACY_TRAINER_KEYS and value is not None
    }


def fit_kwargs(args):
    checkpoint = getattr(args, "resume", None) or getattr(args, "resume_from_checkpoint", None)
    return {"ckpt_path": checkpoint} if checkpoint else {}


def linear_warmup_decay(warmup_steps, total_steps, cosine=True):
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))

    def fn(step):
        step = int(step)
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if not cosine:
            return 1.0
        progress = (step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


def make_optimizer(name, params, learning_rate, weight_decay):
    if name == "adam":
        return __import__("torch").optim.Adam(params, lr=learning_rate, betas=(0.9, 0.999))
    if name == "lars":
        return LARS(
            params,
            lr=learning_rate,
            momentum=0.9,
            weight_decay=weight_decay,
            trust_coefficient=0.001,
        )
    raise NotImplementedError(f"Unknown optimizer: {name}")
