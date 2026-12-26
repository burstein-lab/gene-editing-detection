"""Command-line training for the FCNN and transformer."""
import argparse
import json
import math
import os
import random
from pathlib import Path


def parse_args(argv):
    p = argparse.ArgumentParser(prog="python run.py",
                                description="Train using a separate validation split.")
    p.add_argument("--train", action="store_true", required=True)
    p.add_argument("--model", choices=["fcnn", "transformer"], required=True)
    for name in ("train-data", "validation-data", "output-dir"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--embeddings", type=Path, default=os.getenv("GENE_EMBEDDINGS_PATH"))
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--epochs", type=int, required=True)
    p.add_argument("--learning-rate", type=float, required=True)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--pretrained", type=Path, help="Portable v2 transformer checkpoint")
    p.add_argument("--freeze-layers", type=int, default=0)
    a = p.parse_args(argv)
    if a.batch_size is None:
        a.batch_size = 32 if a.model == "fcnn" else 30
    if min(a.batch_size, a.epochs) < 1 or min(a.num_workers, a.freeze_layers) < 0:
        p.error("Invalid batch size, epoch count, worker count or frozen layer count")
    if not 0 <= a.seed < 2**32 or not 0 < a.learning_rate < math.inf:
        p.error("Expected a uint32 seed and a finite positive learning rate")
    if a.pretrained and a.model != "transformer":
        p.error("--pretrained requires --model transformer")
    if a.freeze_layers and not a.pretrained:
        p.error("--freeze-layers requires --pretrained")
    if not a.embeddings:
        p.error("Provide --embeddings or GENE_EMBEDDINGS_PATH")
    for key in ("train_data", "validation_data", "embeddings", "pretrained"):
        value = getattr(a, key)
        if value is not None:
            if not value.is_file():
                p.error("Missing file: " + str(value))
            setattr(a, key, value.resolve())
    if a.train_data.samefile(a.validation_data):
        p.error("Training and validation files must differ")
    a.output_dir = a.output_dir.resolve()
    if a.output_dir.exists():
        p.error("Choose a new output directory")
    return a


def train(argv):
    a = parse_args(argv)
    import numpy as np
    import torch
    if a.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    import matplotlib
    matplotlib.use("Agg")
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    old_path = os.environ.get("GENE_EMBEDDINGS_PATH")
    cwd = Path.cwd()
    try:
        os.environ["GENE_EMBEDDINGS_PATH"] = str(a.embeddings)
        a.output_dir.mkdir(parents=True)
        os.chdir(str(a.output_dir))
        Path("arguments.json").write_text(json.dumps(vars(a), default=str, indent=2))
        inputs = (str(a.train_data), str(a.validation_data))
        options = dict(batch_size=a.batch_size, num_workers=a.num_workers)
        device = torch.device(a.device)
        if a.model == "fcnn":
            from src.data.fcnn_dataset import load_data_for_seperate_train_and_test_files
            from src.training.fcnn_trainer import initialize_and_train_network
            train_dl, val_dl = load_data_for_seperate_train_and_test_files(*inputs, **options)
            model = initialize_and_train_network(
                train_dl, val_dl, a.epochs, a.learning_rate, device, 5, "training.pt")
            torch.save({"state_dict": model.state_dict(), "model_type": "fcnn",
                        "config": dict(input_size=1505, hidden_size=1024,
                                       num_hidden_layers=5, output_size=1)}, "fcnn.pt")
        else:
            from src.checkpoint_io import load_transformer_checkpoint
            from src.data.transformer_dataset import load_transformer_data
            from src.training.transformer_trainer import train_transformer
            config = dict(nhead=2, nlayers=3, d_hid=302, d_embeddings=302,
                          dropout=0.1, do_positional_embeddings=False)
            initial = None
            if a.pretrained:
                initial = load_transformer_checkpoint(a.pretrained, device="cpu")
                meta = torch.load(str(a.pretrained), map_location="cpu", weights_only=True)
                config = json.loads(meta["model_config_json"])
                del meta
                if a.freeze_layers > len(initial.transformer_encoder.layers):
                    raise ValueError("More layers requested than available")
            train_dl, val_dl, steps = load_transformer_data(*inputs, **options)
            model = train_transformer(
                device, config.get("nlayers", 1), config.get("nhead", 2),
                a.epochs, train_dl, steps, val_dl, "training.pt", a.learning_rate,
                initial_model=initial, num_of_layers_to_freeze=a.freeze_layers)
            torch.save(dict(format_version=2, model_type="transformer",
                            model_config_json=json.dumps(config), sequence_length=5,
                            state_dict=model.state_dict(),
                            frozen_parameter_names=[n for n, v in model.named_parameters()
                                                    if not v.requires_grad]), "transformer.pt")
        print("Training complete. Outputs in", a.output_dir)
        return 0
    finally:
        os.chdir(str(cwd))
        if old_path is None:
            os.environ.pop("GENE_EMBEDDINGS_PATH", None)
        else:
            os.environ["GENE_EMBEDDINGS_PATH"] = old_path
