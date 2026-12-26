import importlib
import unittest


class TestModuleImports(unittest.TestCase):

    def test_repository_imports(self):
        modules = [
            "gene_editing_detection.checkpoint_io",
            "gene_editing_detection.data.dataset",
            "gene_editing_detection.data.fcnn_dataset",
            "gene_editing_detection.data.transformer_dataset",
            "gene_editing_detection.evaluation.fcnn_metrics",
            "gene_editing_detection.evaluation.plots",
            "gene_editing_detection.evaluation.runner",
            "gene_editing_detection.evaluation.sequence_analysis",
            "gene_editing_detection.evaluation.transformer_metrics",
            "gene_editing_detection.models.fcnn",
            "gene_editing_detection.models.transformer",
            "gene_editing_detection.training.fcnn_trainer",
            "gene_editing_detection.training.transformer_trainer",
            "gene_editing_detection.training.utils",
        ]

        for name in modules:
            with self.subTest(module=name):
                importlib.import_module(name)


if __name__ == "__main__":
    unittest.main()
