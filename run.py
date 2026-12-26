import argparse
import os
import sys
import unittest
from pathlib import Path


def check_installation(require_gpu=False):
    import torch

    print("Python:", sys.version.split()[0], flush=True)
    print("PyTorch:", torch.__version__, flush=True)
    print("CUDA build:", torch.version.cuda, flush=True)
    print("GPU available:", torch.cuda.is_available(), flush=True)

    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0), flush=True)

        x = torch.ones((2, 2), device="cuda")
        assert torch.all((x @ x) == 2).item()

        print("GPU execution check passed.", flush=True)

    elif require_gpu:
        print("ERROR: No CUDA GPU is available.")
        return 1

    tests_dir = Path(__file__).resolve().parent / "tests"

    suite = unittest.defaultTestLoader.discover(str(tests_dir))
    result = unittest.TextTestRunner(verbosity=2).run(suite)

    if result.wasSuccessful():
        print("Installation check passed.")
        return 0

    return 1



def run_integration_tests(device="cpu"):

    import torch

    if device == "cuda" and not torch.cuda.is_available():
        print("ERROR: CUDA is not available.")
        return 1

    os.environ["GENE_EDITING_TEST_DEVICE"] = device

    tests_dir = (
        Path(__file__).resolve().parent
        / "tests"
        / "integration"
    )

    suite = unittest.defaultTestLoader.discover(
        str(tests_dir)
    )

    result = unittest.TextTestRunner(
        verbosity=2
    ).run(suite)

    return 0 if result.wasSuccessful() else 1


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--train" in args:
        from src.training.cli import train
        return train(args)
    if "--help" in args or "-h" in args:
        print("Training: python run.py --train --help")
    return existing_commands(args)


def existing_commands(argv=None):
    parser = argparse.ArgumentParser(
        description="Gene Editing Detection - Command Line Interface"
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help="Check the software installation and run automated tests."
    )

    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Require a functioning CUDA GPU during the check."
    )


    parser.add_argument(
        "--integration-test",
        action="store_true",
        help="Run integration tests using artificial datasets."
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default="cpu",
        help="Execution device (default: cpu)."
    )

    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="Evaluate a portable transformer checkpoint."
    )

    parser.add_argument("--checkpoint")
    parser.add_argument("--test-data")
    parser.add_argument("--embeddings")
    parser.add_argument("--output-dir")

    parser.add_argument(
        "--batch-size", type=int, default=30
    )

    parser.add_argument(
        "--num-workers", type=int, default=0
    )

    args = parser.parse_args(argv)

    if sum([
        args.check,
        args.integration_test,
        args.evaluate
    ]) > 1:
        parser.error("Choose one workflow at a time.")

    if args.check:
        return check_installation(args.require_gpu)

    if args.integration_test:
        return run_integration_tests(args.device)

    if args.evaluate:

        embeddings = (
            args.embeddings
            or os.environ.get("GENE_EMBEDDINGS_PATH")
        )

        if not all([
            args.checkpoint,
            args.test_data,
            embeddings,
            args.output_dir
        ]):
            parser.error(
                "Evaluation requires --checkpoint, --test-data, "
                "--embeddings and --output-dir."
            )

        from src.evaluation.runner import evaluate_transformer

        evaluate_transformer(
            checkpoint_path=args.checkpoint,
            test_data_path=args.test_data,
            embeddings_path=embeddings,
            output_dir=args.output_dir,
            device=args.device,
            batch_size=args.batch_size,
            num_workers=args.num_workers
        )

        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
