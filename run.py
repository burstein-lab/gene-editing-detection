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


def main():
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
        help="Device for integration testing (default: cpu)."
    )

    args = parser.parse_args()

    if args.check and args.integration_test:
        parser.error("Choose either --check or --integration-test.")

    if args.check:
        return check_installation(args.require_gpu)

    if args.integration_test:
        return run_integration_tests(args.device)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
