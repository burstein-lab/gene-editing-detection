import argparse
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


def main():
    parser = argparse.ArgumentParser(
        description="Gene Editing Detection - Software Verification"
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

    args = parser.parse_args()

    if args.check:
        return check_installation(args.require_gpu)

    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
