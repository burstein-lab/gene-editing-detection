"""Loading utilities for portable pretrained model checkpoints."""

import json
from pathlib import Path

import torch

from genomic_transformer_genetic_editing_detection import (
    ClassificationTransformerGene2VecEmbeddings
)


def load_transformer_checkpoint(checkpoint_path, device="cpu"):
    """Load a trusted portable transformer checkpoint."""

    path = Path(checkpoint_path)

    if not path.is_file():
        raise FileNotFoundError(
            "Checkpoint not found: {}".format(path)
        )

    checkpoint = torch.load(
        str(path),
        map_location="cpu",
        weights_only=True
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Expected a portable checkpoint dictionary.")

    if checkpoint.get("format_version") != 2:
        raise ValueError("Unsupported checkpoint format.")

    if checkpoint.get("model_type") != "transformer":
        raise ValueError("Expected a transformer checkpoint.")

    if checkpoint.get("sequence_length") != 5:
        raise ValueError("Unsupported sequence length.")

    model = ClassificationTransformerGene2VecEmbeddings(
        **json.loads(checkpoint["model_config_json"])
    )

    model.load_state_dict(
        checkpoint["state_dict"],
        strict=True
    )

    frozen_names = set(
        checkpoint.get("frozen_parameter_names", [])
    )

    parameter_names = {
        name for name, _ in model.named_parameters()
    }

    if not frozen_names.issubset(parameter_names):
        raise ValueError(
            "Checkpoint contains unknown frozen parameters."
        )

    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            name not in frozen_names
        )

    model.to(device)
    model.eval()

    return model
