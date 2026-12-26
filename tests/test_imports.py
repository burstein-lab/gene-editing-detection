import importlib
import unittest


class TestModuleImports(unittest.TestCase):

    def test_repository_imports(self):
        modules = [
            "src.checkpoint_io",
            "src.data.dataset",
            "src.data.fcnn_dataset",
            "src.data.transformer_dataset",
            "src.evaluation.fcnn_metrics",
            "src.evaluation.plots",
            "src.evaluation.runner",
            "src.evaluation.sequence_analysis",
            "src.evaluation.transformer_metrics",
            "src.models.fcnn",
            "src.models.transformer",
            "src.training.fcnn_trainer",
            "src.training.transformer_trainer",
            "src.training.utils",
        ]

        for name in modules:
            with self.subTest(module=name):
                importlib.import_module(name)


if __name__ == "__main__":
    unittest.main()
