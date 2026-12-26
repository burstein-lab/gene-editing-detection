"""Integration tests using mock datasets and artificial embeddings."""

import os
import sys
import hashlib
import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from contextlib import contextmanager

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.data import fcnn_dataset as fcnn_data
from src.training import fcnn_trainer
from src.evaluation import fcnn_metrics as fcnn_eval
import src.data.dataset as dataset
from src.models import transformer
from src.training import transformer_trainer
from src.evaluation import transformer_metrics as transformer_eval
import src.data.transformer_dataset as transformer_data


# Configuration

MOCK_DATA = ROOT / "tests" / "mock_data"

EPOCHS = 2
DEVICE = torch.device(
    os.environ.get("GENE_EDITING_TEST_DEVICE", "cpu")
)

if DEVICE.type == "cuda" and not torch.cuda.is_available():
    raise RuntimeError("CUDA requested but no GPU is available")

print("Integration test device:", DEVICE)

LEARNING_RATE = 0.0001

DATASETS = {
    "random": (
        MOCK_DATA / "mock_train_no_insert_dbs.tsv",
        MOCK_DATA / "mock_test_no_insert_dbs.tsv"
    ),
    "malicious": (
        MOCK_DATA / "mock_train_mal_insert.tsv",
        MOCK_DATA / "mock_test_mal_insert.tsv"
    )
}


def validate_mock_file(path, expected_rows):
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing mock dataset: {}".format(path))

    if path.stat().st_size > 1024 * 1024:
        raise ValueError("Mock dataset is unexpectedly large")

    df = pd.read_csv(
        path,
        sep="\t",
        index_col=0,
        nrows=expected_rows + 1
    )

    if len(df) != expected_rows:
        raise ValueError(
            "{}: expected {} samples, found {}".format(
                path.name, expected_rows, len(df)
            )
        )

    required_columns = [
        "gene_1_word",
        "gene_2_word",
        "gene_3_word",
        "gene_4_word",
        "gene_5_word",
        "contig",
        "label"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError("Missing column: {}".format(column))

    if df["label"].isna().any() or set(df["label"]) != {0, 1}:
        raise ValueError("Both binary labels are required")

    if df[required_columns].isna().any().any():
        raise ValueError("Unexpected missing values")

    print(
        "Validated {}: {} samples".format(
            path.name, len(df)
        )
    )


class ArtificialEmbeddings:
    """Deterministic mock vectors, independent of real embeddings."""

    def __getitem__(self, token):
        digest = hashlib.sha256(
            str(token).encode("utf-8")
        ).digest()

        seed = int.from_bytes(digest[:4], "little")

        return np.random.RandomState(seed).normal(
            0, 0.1, 300
        ).astype(np.float32)


@contextmanager
def working_directory(path):
    path.mkdir(parents=True, exist_ok=True)

    original = os.getcwd()
    os.chdir(str(path))

    try:
        yield
    finally:
        os.chdir(original)


class TestWorkflows(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))

        for train, test in DATASETS.values():
            validate_mock_file(train, 1000)
            validate_mock_file(test, 100)

    def setUp(self):
        torch.manual_seed(42)
        np.random.seed(42)

        temporary = tempfile.TemporaryDirectory(
            prefix="integration_",
            dir=str(ROOT / "tests" / "integration")
        )

        self.addCleanup(temporary.cleanup)
        self.output = Path(temporary.name)

        marker = self.output / "mock_embeddings.txt"
        marker.write_text("Mock embeddings")

        environment = patch.dict(
            os.environ,
            {"GENE_EMBEDDINGS_PATH": str(marker)}
        )

        environment.start()
        self.addCleanup(environment.stop)

        embeddings = patch.object(
            dataset.Embeddings,
            "load_embeddings",
            return_value=SimpleNamespace(
                wv=ArtificialEmbeddings()
            )
        )

        embeddings.start()
        self.addCleanup(embeddings.stop)

    def assert_loader(self, loader, expected_rows, width):

        total = 0

        for batch in loader:
            self.assertEqual(len(batch), 5)

            samples, labels = batch[:2]

            self.assertEqual(
                tuple(samples.shape[-2:]),
                (5, width)
            )

            self.assertEqual(
                samples.shape[0],
                labels.shape[0]
            )

            self.assertTrue(
                torch.isfinite(samples).all().item()
            )

            total += len(labels)

        self.assertEqual(total, expected_rows)

    def assert_metrics(self, metrics):

        self.assertEqual(len(metrics), 7)
        self.assertTrue(np.isfinite(metrics).all())

        self.assertGreaterEqual(metrics[1], 0)

        for i in (0, 2, 3, 4, 5, 6):
            self.assertTrue(0 <= metrics[i] <= 1)

    def assert_plots(self):

        expected = [
            "roc_curve.svg",
            "precision_recall_curve.svg",
            "probability_histogram.png"
        ]

        for filename in expected:
            self.assertTrue(
                any(
                    p.stat().st_size > 0
                    for p in Path.cwd().rglob(filename)
                ),
                "Missing plot: {}".format(filename)
            )

    def test_fcnn_loaders(self):

        for name, (train, test) in DATASETS.items():

            with self.subTest(dataset=name):

                train_dl, test_dl = (
                    fcnn_data.load_data_for_seperate_train_and_test_files(
                        str(train),
                        str(test),
                        num_workers=0
                    )
                )

                self.assert_loader(train_dl, 1000, 301)
                self.assert_loader(test_dl, 100, 301)

                test_only = fcnn_data.load_data_for_test_only(
                    str(test),
                    num_workers=0
                )

                self.assert_loader(test_only, 100, 301)


    def test_nonconsecutive_indices(self):
        """Verify both models can load data with arbitrary row indices."""

        for name, (_, test) in DATASETS.items():
            with self.subTest(dataset=name):

                df = pd.read_csv(test, sep="\t", index_col=0)

                # Create deliberately nonconsecutive indices.
                df.index = np.arange(len(df)) * 3 + 100

                temporary_file = self.output / (
                    name + "_nonconsecutive.tsv"
                )

                df.to_csv(temporary_file, sep="\t", index=True)

                fcnn_loader = fcnn_data.load_data_for_test_only(
                    str(temporary_file),
                    num_workers=0
                )

                self.assert_loader(fcnn_loader, len(df), 301)

                transformer_loader = transformer_data.load_transformer_data(
                    None,
                    str(temporary_file),
                    num_workers=0,
                    just_test=True
                )

                self.assert_loader(transformer_loader, len(df), 302)


    def test_training_cli(self):
        import run
        from src.checkpoint_io import load_transformer_checkpoint
        root = Path(__file__).resolve().parents[1] / "mock_data"
        for name in ("fcnn", "transformer", "finetune"):
            folder = self.output / name
            model = "transformer" if name == "finetune" else name
            args = ["--train", "--model", model, "--epochs", "1",
                    "--learning-rate", "0.0001", "--batch-size", "50",
                    "--train-data", str(root / "mock_train_no_insert_dbs.tsv"),
                    "--validation-data", str(root / "mock_test_no_insert_dbs.tsv"),
                    "--device", os.environ.get("GENE_EDITING_TEST_DEVICE", "cpu"),
                    "--output-dir", str(folder)]
            if name == "finetune":
                args += ["--pretrained", str(self.output / "transformer/transformer.pt"),
                         "--freeze-layers", "1"]
            self.assertEqual(run.main(args), 0)
            path = folder / (model + ".pt")
            self.assertTrue(path.is_file())
            if model == "transformer":
                loaded = load_transformer_checkpoint(path)
                if name == "finetune":
                    self.assertFalse(any(p.requires_grad for p in
                                         loaded.transformer_encoder.layers[0].parameters()))
            else:
                self.assertTrue(torch.load(str(path), map_location="cpu",
                                            weights_only=True)["state_dict"])


    def test_evaluation_runner(self):
        """Verify the command-line evaluation workflow."""

        import json
        import run

        config = {
            "nhead": 2,
            "d_hid": 302,
            "nlayers": 3,
            "d_embeddings": 302,
            "dropout": 0.1,
            "do_positional_embeddings": False
        }

        model = transformer.ClassificationTransformerGene2VecEmbeddings(
            **config
        )

        checkpoint = self.output / "mock_portable.pt"

        torch.save({
            "format_version": 2,
            "model_type": "transformer",
            "model_config_json": json.dumps(config),
            "sequence_length": 5,
            "state_dict": model.state_dict(),
            "frozen_parameter_names": []
        }, str(checkpoint))

        results_dir = self.output / "runner_results"

        exit_code = run.main([
            "--evaluate",
            "--checkpoint", str(checkpoint),
            "--test-data", str(DATASETS["random"][1]),
            "--embeddings", os.environ["GENE_EMBEDDINGS_PATH"],
            "--output-dir", str(results_dir),
            "--device", str(DEVICE)
        ])

        self.assertEqual(exit_code, 0)

        metrics_path = results_dir / "metrics.json"

        self.assertTrue(metrics_path.is_file())

        with metrics_path.open() as handle:
            results = json.load(handle)

        self.assertEqual(results["samples"], 100)

        self.assertEqual(
            set(results["metrics"]),
            {
                "accuracy", "loss", "precision",
                "recall", "f1", "auroc", "auprc"
            }
        )

        self.assertTrue(
            np.isfinite(
                list(results["metrics"].values())
            ).all()
        )

    def test_transformer_loaders(self):

        for name, (train, test) in DATASETS.items():

            with self.subTest(dataset=name):

                train_dl, test_dl, _ = (
                    transformer_data.load_transformer_data(
                        str(train),
                        str(test),
                        num_workers=0
                    )
                )

                self.assert_loader(train_dl, 1000, 302)
                self.assert_loader(test_dl, 100, 302)

                test_only = transformer_data.load_transformer_data(
                    None,
                    str(test),
                    num_workers=0,
                    just_test=True
                )

                self.assert_loader(test_only, 100, 302)

    def run_fcnn(self, name):

        train, test = DATASETS[name]

        with working_directory(self.output / name):

            train_dl, test_dl = (
                fcnn_data.load_data_for_seperate_train_and_test_files(
                    str(train),
                    str(test),
                    num_workers=0
                )
            )

            checkpoint = str(Path.cwd() / "mock_fcnn.pt")

            model = fcnn_trainer.initialize_and_train_network(
                train_dl,
                test_dl,
                num_epochs=EPOCHS,
                learning_rate=LEARNING_RATE,
                device=DEVICE,
                sentence_size=5,
                model_filepath=checkpoint
            )

            # A short run may not reach the periodic save interval.
            torch.save(model, checkpoint)

            restored = torch.load(
                checkpoint,
                map_location=DEVICE
            )

            test_dl = fcnn_data.load_data_for_test_only(
                str(test),
                num_workers=0
            )

            metrics = fcnn_eval.evaluate_model(
                restored,
                test_dl,
                DEVICE,
                step=0
            )

            self.assert_metrics(metrics)
            self.assert_plots()

    def test_fcnn_random(self):
        self.run_fcnn("random")

    def test_fcnn_malicious(self):
        self.run_fcnn("malicious")

    def run_transformer(self, train, test, checkpoint, **kwargs):

        def synchronous_loader(*args, **loader_kwargs):
            loader_kwargs["num_workers"] = 0

            return transformer_data.load_transformer_data(
                *args, **loader_kwargs
            )

        with patch.object(
            transformer_trainer,
            "return_gpu_device",
            return_value=DEVICE
        ), patch.object(
            transformer_trainer,
            "load_transformer_data",
            side_effect=synchronous_loader
        ):

            transformer_trainer.transformer_pipeline(
                str(train) if train is not None else None,
                str(test),
                str(checkpoint),
                num_encoder_layers=3,
                num_ma_heads=2,
                epochs=EPOCHS,
                lr=LEARNING_RATE,
                **kwargs
            )

    def check_transformer_checkpoint(self, checkpoint, test):

        self.assertTrue(checkpoint.is_file())

        self.run_transformer(
            None,
            test,
            checkpoint,
            just_test=True
        )

        model = torch.load(
            str(checkpoint),
            map_location=DEVICE
        )

        test_dl = transformer_data.load_transformer_data(
            None,
            str(test),
            num_workers=0,
            just_test=True
        )

        metrics = transformer_eval.evaluate_model(
            model,
            torch.nn.BCELoss(),
            test_dl,
            DEVICE,
            step=0
        )

        self.assert_metrics(metrics)
        self.assert_plots()

    def test_transformer_two_stage(self):

        train_a, test_a = DATASETS["random"]
        train_b, test_b = DATASETS["malicious"]

        pretrained = self.output / "mock_pretrained.pt"
        finetuned = self.output / "mock_finetuned.pt"

        with working_directory(self.output / "pretraining"):

            self.run_transformer(
                train_a,
                test_a,
                pretrained
            )

            self.check_transformer_checkpoint(
                pretrained,
                test_a
            )

        with working_directory(self.output / "finetuning"):

            self.run_transformer(
                train_b,
                test_b,
                finetuned,
                pretrained_filepath=str(pretrained),
                num_layers_to_freeze=1
            )

            self.check_transformer_checkpoint(
                finetuned,
                test_b
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
