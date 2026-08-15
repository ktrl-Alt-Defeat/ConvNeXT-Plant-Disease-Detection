"""
Comprehensive Unit Test Suite for ConvNeXt-Small Production FastAPI Deployment.

Covers all 16 required test cases:
1. Application import
2. Root endpoint (GET /)
3. Health endpoint (GET /health)
4. Model loading
5. ConvNeXt-Small identity
6. 38 classes
7. Class mapping
8. Preprocessing output shape
9. Prediction response
10. Top-5 response
11. Confidence range
12. Invalid image handling
13. Missing file handling
14. Device selection
15. Inference mode
16. No parameter modification
"""

import io
from pathlib import Path
import unittest

from fastapi.testclient import TestClient
import numpy as np
from PIL import Image
import torch

from deployment.app import app
from deployment.config import (
    DEFAULT_CHECKPOINT_PATH,
    DEFAULT_CLASS_MAPPING_PATH,
    EXPECTED_NUM_CLASSES,
    MODEL_NAME,
)
from deployment.model import ConvNeXtInferenceService
from deployment.preprocessing import (
    get_inference_transforms,
    validate_and_preprocess_image,
)
from src.convnext_model import ConvNeXtSmall


class TestDeployment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Create a synthetic in-memory image for test payloads
        cls.img_byte_arr = io.BytesIO()
        test_img = Image.new("RGB", (300, 300), color=(100, 150, 200))
        test_img.save(cls.img_byte_arr, format="JPEG")
        cls.valid_image_bytes = cls.img_byte_arr.getvalue()

        # Initialize client using context manager to trigger lifespan startup
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    # 1. APPLICATION IMPORT
    def test_01_application_import(self):
        """TEST 01: Application and core modules import without error."""
        from deployment.app import app as imported_app
        from deployment.model import ConvNeXtInferenceService as ImportedService
        self.assertIsNotNone(imported_app)
        self.assertIsNotNone(ImportedService)

    # 2. ROOT ENDPOINT
    def test_02_root_endpoint(self):
        """TEST 02: GET / returns 200 OK and valid service metadata."""
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["api_name"], "ConvNeXt-Small Crop Disease Classification API")
        self.assertEqual(data["model_name"], MODEL_NAME)
        self.assertEqual(data["num_classes"], EXPECTED_NUM_CLASSES)
        self.assertEqual(data["status"], "running")

    # 3. HEALTH ENDPOINT
    def test_03_health_endpoint(self):
        """TEST 03: GET /health returns 200 OK and healthy model status."""
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        self.assertEqual(data["model_name"], MODEL_NAME)
        self.assertEqual(data["num_classes"], EXPECTED_NUM_CLASSES)
        self.assertIn(data["device"], ["cuda", "cpu"])

    # 4. MODEL LOADING
    def test_04_model_loading(self):
        """TEST 04: ConvNeXtInferenceService initializes model and checkpoint in memory."""
        service = ConvNeXtInferenceService()
        self.assertTrue(service.is_ready)
        self.assertIsNotNone(service.model)

    # 5. CONVNEXT-SMALL IDENTITY
    def test_05_convnext_small_identity(self):
        """TEST 05: Loaded model is an instance of ConvNeXtSmall architecture."""
        service = ConvNeXtInferenceService()
        self.assertIsInstance(service.model, ConvNeXtSmall)

    # 6. 38 CLASSES
    def test_06_38_classes(self):
        """TEST 06: Model classification head has exactly 38 output classes."""
        service = ConvNeXtInferenceService()
        self.assertEqual(service.model.num_classes, 38)
        self.assertEqual(service.model.head.out_features, 38)

    # 7. CLASS MAPPING
    def test_07_class_mapping(self):
        """TEST 07: Class mapping contains 38 unique classes indexed 0 to 37."""
        service = ConvNeXtInferenceService()
        self.assertEqual(len(service.class_to_idx), 38)
        self.assertEqual(len(service.idx_to_class), 38)
        self.assertEqual(set(service.class_to_idx.values()), set(range(38)))

    # 8. PREPROCESSING OUTPUT SHAPE
    def test_08_preprocessing_output_shape(self):
        """TEST 08: Preprocessing converts raw image bytes into [1, 3, 224, 224] float32 tensor."""
        trans = get_inference_transforms(image_size=224)
        tensor = validate_and_preprocess_image(self.valid_image_bytes, trans)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))
        self.assertEqual(tensor.dtype, torch.float32)

    # 9. PREDICTION RESPONSE
    def test_09_prediction_response(self):
        """TEST 09: POST /predict returns 200 OK with predicted class and confidence."""
        files = {"file": ("test_leaf.jpg", self.valid_image_bytes, "image/jpeg")}
        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertIn("predicted_class", data)
        self.assertIn("confidence", data)
        self.assertIn("confidence_percentage", data)
        self.assertIn("top_5_predictions", data)
        self.assertIsInstance(data["predicted_class"], str)

    # 10. TOP-5 RESPONSE
    def test_10_top5_response(self):
        """TEST 10: POST /predict returns ranked list of exactly 5 predictions."""
        files = {"file": ("test_leaf.jpg", self.valid_image_bytes, "image/jpeg")}
        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        top5 = data["top_5_predictions"]
        self.assertEqual(len(top5), 5)
        # Check sorting: highest confidence first
        confs = [item["confidence"] for item in top5]
        self.assertEqual(confs, sorted(confs, reverse=True))

    # 11. CONFIDENCE RANGE
    def test_11_confidence_range(self):
        """TEST 11: Top-1 and Top-5 confidences are within valid probability ranges."""
        files = {"file": ("test_leaf.jpg", self.valid_image_bytes, "image/jpeg")}
        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertGreaterEqual(data["confidence"], 0.0)
        self.assertLessEqual(data["confidence"], 1.0)
        self.assertAlmostEqual(data["confidence_percentage"], data["confidence"] * 100.0, places=1)
        for item in data["top_5_predictions"]:
            self.assertGreaterEqual(item["confidence"], 0.0)
            self.assertLessEqual(item["confidence"], 1.0)

    # 12. INVALID IMAGE
    def test_12_invalid_image_handling(self):
        """TEST 12: Corrupted or non-image bytes return HTTP 400 Bad Request."""
        corrupted_bytes = b"NOT_A_VALID_IMAGE_DATA_12345"
        files = {"file": ("corrupt.jpg", corrupted_bytes, "image/jpeg")}
        response = self.client.post("/predict", files=files)
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("error", data)

    # 13. MISSING FILE
    def test_13_missing_file_handling(self):
        """TEST 13: Request without file payload returns HTTP 422 or HTTP 400."""
        response = self.client.post("/predict", data={})
        self.assertIn(response.status_code, [400, 422])

    # 14. DEVICE SELECTION
    def test_14_device_selection(self):
        """TEST 14: Device is correctly selected (cuda if available, else cpu)."""
        service = ConvNeXtInferenceService()
        if torch.cuda.is_available():
            self.assertEqual(service.device.type, "cuda")
        else:
            self.assertEqual(service.device.type, "cpu")

    # 15. INFERENCE MODE
    def test_15_inference_mode(self):
        """TEST 15: Inference runs with gradients disabled and model in eval mode."""
        service = ConvNeXtInferenceService()
        self.assertFalse(service.model.training)
        dummy_tensor = torch.randn(1, 3, 224, 224)
        result = service.predict(dummy_tensor)
        self.assertIn("predicted_class", result)
        # Ensure no gradient tracked on model parameters
        for p in service.model.parameters():
            self.assertIsNone(p.grad)

    # 16. NO PARAMETER MODIFICATION
    def test_16_no_parameter_modification(self):
        """TEST 16: Inference passes do not modify any model weights or biases."""
        service = ConvNeXtInferenceService()
        self.assertTrue(service.verify_parameter_immutability())
        dummy_tensor = torch.randn(1, 3, 224, 224)
        for _ in range(5):
            _ = service.predict(dummy_tensor)
        self.assertTrue(service.verify_parameter_immutability())


if __name__ == "__main__":
    unittest.main()
