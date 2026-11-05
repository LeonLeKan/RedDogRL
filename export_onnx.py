# Copyright (c) 2026, redDog RL contributors.
# SPDX-License-Identifier: BSD-3-Clause

"""Export the deployable encoder + actor as a 354 -> 16 ONNX policy."""

import argparse
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import red_dog_utils as utils

parser = argparse.ArgumentParser(description="Export the redDog HIM-59 policy to ONNX.")
parser.add_argument("--task", type=str, default=utils.DEFAULT_TASK)
parser.add_argument("--checkpoint", type=str, default=None)
parser.add_argument("--output", type=str, default=os.path.join("exported", "redDog_him59.onnx"))
args_cli = parser.parse_args()


def main(train_cfg, checkpoint: str, output: str) -> None:
    import torch

    from him import HimActor, build_onnx_model

    actor = HimActor(
        history_length=train_cfg.history_length,
        frame_dim=train_cfg.frame_dim,
        latent_dim=train_cfg.latent_dim,
        encoder_hidden_dims=train_cfg.encoder_hidden_dims,
        target_hidden_dims=train_cfg.target_hidden_dims,
        actor_hidden_dims=train_cfg.actor_hidden_dims,
        activation=train_cfg.activation,
        num_prototype=train_cfg.num_prototype,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    actor.load_state_dict(state["actor"])

    model = build_onnx_model(actor).cpu()
    dummy = torch.zeros(1, train_cfg.history_length * train_cfg.frame_dim)
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        output,
        export_params=True,
        opset_version=17,
        dynamo=False,
        input_names=["obs"],
        output_names=["actions"],
        dynamic_axes={"obs": {0: "batch"}, "actions": {0: "batch"}},
    )
    print(f"[INFO] exported {output}: input [batch, {dummy.shape[1]}] -> output [batch, 16]")


if __name__ == "__main__":
    import config.tasks  # noqa: F401

    _, train_cfg = utils.load_cfgs(args_cli.task)
    checkpoint = utils.resolve_checkpoint(args_cli.checkpoint, train_cfg.experiment_name)
    main(train_cfg, checkpoint, args_cli.output)
