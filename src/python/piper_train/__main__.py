import argparse
import json
import logging
from pathlib import Path
from typing import Any, Dict

import torch
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from .vits.lightning import VitsModel

_LOGGER = logging.getLogger(__package__)


def add_trainer_arguments(parser: argparse.ArgumentParser) -> None:
    """Add the common trainer arguments used by Piper training."""
    parser.add_argument(
        "--accelerator",
        default="auto",
        help="PyTorch Lightning accelerator (default: auto)",
    )
    parser.add_argument(
        "--devices",
        default="auto",
        help="Trainer devices value, e.g. auto, 1, or 0,1",
    )
    parser.add_argument("--strategy", help="Distributed training strategy")
    parser.add_argument(
        "--precision",
        default="32",
        help="Trainer precision, e.g. 32, 16-mixed, bf16-mixed",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=1000,
        help="Maximum training epochs (default: 1000)",
    )
    parser.add_argument(
        "--default-root-dir",
        help="Default output/checkpoint directory for training runs",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        help="Resume training from a checkpoint path",
    )
    parser.add_argument(
        "--gradient-clip-val",
        type=float,
        default=0.0,
        help="Gradient clipping value for the trainer",
    )
    parser.add_argument(
        "--log-every-n-steps",
        type=int,
        default=50,
        help="How often to log training metrics",
    )


def main():
    logging.basicConfig(level=logging.DEBUG)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir", required=True, help="Path to pre-processed dataset directory"
    )
    parser.add_argument(
        "--checkpoint-epochs",
        type=int,
        help="Save checkpoint every N epochs (default: 1)",
    )
    parser.add_argument(
        "--quality",
        default="medium",
        choices=("x-low", "medium", "high"),
        help="Quality/size of model (default: medium)",
    )
    parser.add_argument(
        "--resume_from_single_speaker_checkpoint",
        help="For multi-speaker models only. Converts a single-speaker checkpoint to multi-speaker and resumes training",
    )
    add_trainer_arguments(parser)
    VitsModel.add_model_specific_args(parser)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    _LOGGER.debug(args)

    args.dataset_dir = Path(args.dataset_dir)
    if not args.default_root_dir:
        args.default_root_dir = args.dataset_dir

    torch.backends.cudnn.benchmark = True
    torch.manual_seed(args.seed)

    config_path = args.dataset_dir / "config.json"
    dataset_path = args.dataset_dir / "dataset.jsonl"

    with open(config_path, "r", encoding="utf-8") as config_file:
        # See preprocess.py for format
        config = json.load(config_file)
        num_symbols = int(config["num_symbols"])
        num_speakers = int(config["num_speakers"])
        sample_rate = int(config["audio"]["sample_rate"])

    trainer_kwargs: Dict[str, Any] = {
        "accelerator": args.accelerator,
        "devices": int(args.devices) if str(args.devices).isdigit() else args.devices,
        "precision": args.precision,
        "max_epochs": args.max_epochs,
        "default_root_dir": args.default_root_dir,
        "gradient_clip_val": args.gradient_clip_val,
        "log_every_n_steps": args.log_every_n_steps,
    }
    if args.strategy:
        trainer_kwargs["strategy"] = args.strategy

    if args.checkpoint_epochs is not None:
        trainer_kwargs["callbacks"] = [
            ModelCheckpoint(every_n_epochs=args.checkpoint_epochs)
        ]
        _LOGGER.debug(
            "Checkpoints will be saved every %s epoch(s)", args.checkpoint_epochs
        )

    trainer = Trainer(**trainer_kwargs)

    dict_args = vars(args)
    if args.quality == "x-low":
        dict_args["hidden_channels"] = 96
        dict_args["inter_channels"] = 96
        dict_args["filter_channels"] = 384
    elif args.quality == "high":
        dict_args["resblock"] = "1"
        dict_args["resblock_kernel_sizes"] = (3, 7, 11)
        dict_args["resblock_dilation_sizes"] = (
            (1, 3, 5),
            (1, 3, 5),
            (1, 3, 5),
        )
        dict_args["upsample_rates"] = (8, 8, 2, 2)
        dict_args["upsample_initial_channel"] = 512
        dict_args["upsample_kernel_sizes"] = (16, 16, 4, 4)

    model = VitsModel(
        num_symbols=num_symbols,
        num_speakers=num_speakers,
        sample_rate=sample_rate,
        dataset=[dataset_path],
        **dict_args,
    )

    if args.resume_from_single_speaker_checkpoint:
        assert (
            num_speakers > 1
        ), "--resume_from_single_speaker_checkpoint is only for multi-speaker models. Use --resume_from_checkpoint for single-speaker models."

        # Load single-speaker checkpoint
        _LOGGER.debug(
            "Resuming from single-speaker checkpoint: %s",
            args.resume_from_single_speaker_checkpoint,
        )
        model_single = VitsModel.load_from_checkpoint(
            args.resume_from_single_speaker_checkpoint,
            dataset=None,
        )
        g_dict = model_single.model_g.state_dict()
        for key in list(g_dict.keys()):
            # Remove keys that can't be copied over due to missing speaker embedding
            if (
                key.startswith("dec.cond")
                or key.startswith("dp.cond")
                or ("enc.cond_layer" in key)
            ):
                g_dict.pop(key, None)

        # Copy over the multi-speaker model, excluding keys related to the
        # speaker embedding (which is missing from the single-speaker model).
        load_state_dict(model.model_g, g_dict)
        load_state_dict(model.model_d, model_single.model_d.state_dict())
        _LOGGER.info(
            "Successfully converted single-speaker checkpoint to multi-speaker"
        )

    fit_kwargs: Dict[str, Any] = {}
    if args.resume_from_checkpoint:
        fit_kwargs["ckpt_path"] = args.resume_from_checkpoint

    trainer.fit(model, **fit_kwargs)


def load_state_dict(model, saved_state_dict):
    state_dict = model.state_dict()
    new_state_dict = {}

    for k, v in state_dict.items():
        if k in saved_state_dict:
            # Use saved value
            new_state_dict[k] = saved_state_dict[k]
        else:
            # Use initialized value
            _LOGGER.debug("%s is not in the checkpoint", k)
            new_state_dict[k] = v

    model.load_state_dict(new_state_dict)


# -----------------------------------------------------------------------------


if __name__ == "__main__":
    main()
