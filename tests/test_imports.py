import importlib
import unittest


class TestModuleImports(unittest.TestCase):

    def test_repository_imports(self):
        modules = [
            "dataset_genetic_editing_detection",
            "transformer_dataset_w2v_embeddings",
            "classification_nn_genetic_editing_detection",
            "genomic_transformer_evaluations_genetic_editing_detection",
            "genomic_transformer_genetic_editing_detection"
        ]

        for name in modules:
            with self.subTest(module=name):
                importlib.import_module(name)


if __name__ == "__main__":
    unittest.main()
