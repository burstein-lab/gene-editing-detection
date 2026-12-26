import os
import unittest
from unittest.mock import patch

import gene_editing_detection.data.dataset as dataset


class TestConfiguration(unittest.TestCase):

    def test_explicit_path(self):
        with patch.dict(os.environ, {
            "GENE_EMBEDDINGS_PATH": "/example/environment"
        }):
            self.assertEqual(
                dataset.resolve_embeddings_model_path("/example/explicit"),
                "/example/explicit"
            )

    def test_environment_path(self):
        with patch.dict(os.environ, {
            "GENE_EMBEDDINGS_PATH": "/example/environment"
        }):
            self.assertEqual(
                dataset.resolve_embeddings_model_path(),
                "/example/environment"
            )

    def test_missing_path(self):
        with patch.dict(os.environ, {"GENE_EMBEDDINGS_PATH": ""}):
            with patch.object(dataset, "EMBEDDINGS_MODEL_PATH", None):
                with self.assertRaises(ValueError):
                    dataset.resolve_embeddings_model_path()


if __name__ == "__main__":
    unittest.main()
