import ast
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


class TestSourceCode(unittest.TestCase):

    def test_python_syntax(self):
        """Verify that all Python source files compile."""
        files = sorted(REPO_ROOT.glob("*.py"))
        self.assertTrue(files, "No Python source files found")

        for path in files:
            with self.subTest(file=path.name):
                compile(path.read_bytes(), str(path), "exec")

    def test_no_wandb_dependency(self):
        """Verify that no Python source file imports W&B."""
        for path in sorted(REPO_ROOT.glob("*.py")):
            with self.subTest(file=path.name):
                tree = ast.parse(path.read_bytes(), filename=str(path))

                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            self.assertNotEqual(
                                alias.name.split(".")[0], "wandb"
                            )

                    elif isinstance(node, ast.ImportFrom):
                        module = node.module or ""
                        self.assertNotEqual(
                            module.split(".")[0], "wandb"
                        )


if __name__ == "__main__":
    unittest.main()
