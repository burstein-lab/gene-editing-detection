"""Command-line evaluation workflow for portable checkpoints."""

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import torch

from gene_editing_detection.checkpoint_io import load_transformer_checkpoint

from gene_editing_detection.data.transformer_dataset import (
    load_transformer_data
)

from gene_editing_detection.evaluation.transformer_metrics import (
    evaluate_model
)


def evaluate_transformer(
    checkpoint_path,
    test_data_path,
    embeddings_path,
    output_dir,
    device="cpu",
    batch_size=30,
    num_workers=0
):

    checkpoint_path = Path(checkpoint_path).resolve()
    test_data_path = Path(test_data_path).resolve()
    embeddings_path = Path(embeddings_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not checkpoint_path.is_file():
        raise FileNotFoundError(str(checkpoint_path))

    if not test_data_path.is_file():
        raise FileNotFoundError(str(test_data_path))

    if not embeddings_path.exists():
        raise FileNotFoundError(str(embeddings_path))

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    if batch_size < 1 or num_workers < 0:
        raise ValueError("Invalid DataLoader configuration.")

    device = torch.device(device)

    # Avoid accidentally overwriting previous evaluation results.
    output_dir.mkdir(parents=True, exist_ok=False)

    previous_directory = os.getcwd()
    previous_embeddings = os.environ.get("GENE_EMBEDDINGS_PATH")

    try:
        os.environ["GENE_EMBEDDINGS_PATH"] = str(embeddings_path)

        os.chdir(str(output_dir))

        model = load_transformer_checkpoint(
            checkpoint_path,
            device=device
        )

        test_loader = load_transformer_data(
            None,
            str(test_data_path),
            batch_size=batch_size,
            num_workers=num_workers,
            just_test=True
        )

        values = evaluate_model(
            model,
            torch.nn.BCELoss(),
            test_loader,
            device,
            step=0
        )

        metric_names = [
            "accuracy",
            "loss",
            "precision",
            "recall",
            "f1",
            "auroc",
            "auprc"
        ]

        results = {
            "checkpoint": checkpoint_path.name,
            "dataset": test_data_path.name,
            "samples": len(test_loader.dataset),
            "device": str(device),
            "batch_size": batch_size,
            "decision_threshold": 0.5,
            "metrics": {
                name: float(value)
                for name, value in zip(metric_names, values)
            }
        }

        with open("metrics.json", "w") as handle:
            json.dump(
                results,
                handle,
                indent=4,
                allow_nan=False
            )

        print(json.dumps(results, indent=4))
        print("Results saved in:", output_dir)

        return results

    finally:
        os.chdir(previous_directory)

        if previous_embeddings is None:
            os.environ.pop("GENE_EMBEDDINGS_PATH", None)
        else:
            os.environ["GENE_EMBEDDINGS_PATH"] = previous_embeddings
