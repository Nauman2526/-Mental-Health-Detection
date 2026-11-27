import base64
import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from services.face_service import (
    EMOTIONS,
    FaceInputError,
    MAX_IMAGE_BYTES,
    _decode_image_input,
    predict_face,
)
from services.fusion_service import fuse_multimodal_signals


def make_png(width=160, height=160):
    output = io.BytesIO()
    Image.new("RGB", (width, height), (120, 130, 140)).save(output, format="PNG")
    return output.getvalue()


class FakeKerasModel:
    def predict(self, _image, verbose=0):
        return np.asarray([[0.05, 0.70, 0.05, 0.05, 0.05, 0.03, 0.04, 0.03]])


class FacePipelineTests(unittest.TestCase):
    def test_labels_have_expected_eight_classes(self):
        self.assertEqual(
            EMOTIONS,
            [
                "Neutral",
                "Happiness",
                "Surprise",
                "Sadness",
                "Anger",
                "Disgust",
                "Fear",
                "Contempt",
            ],
        )

    def test_rejects_invalid_image_bytes(self):
        with self.assertRaises(FaceInputError):
            _decode_image_input(b"not an image")

    def test_rejects_oversized_image_before_decode(self):
        with self.assertRaises(FaceInputError) as context:
            _decode_image_input(b"x" * (MAX_IMAGE_BYTES + 1))
        self.assertEqual(context.exception.status_code, 413)

    def test_rejects_unapproved_data_url_type(self):
        payload = base64.b64encode(make_png()).decode("ascii")
        with self.assertRaises(FaceInputError):
            _decode_image_input(f"data:image/gif;base64,{payload}")

    @patch("services.face_service.get_face_model", return_value=(None, None))
    def test_unavailable_model_never_returns_neutral_placeholder(self, _model):
        result = predict_face(make_png())
        self.assertEqual(result["status"], "unavailable")
        self.assertFalse(result["evaluated"])
        self.assertIsNone(result["prediction"])
        self.assertEqual(result["probabilities"], {})

    @patch("services.face_service._detect_faces", return_value=[])
    @patch("services.face_service.get_face_model", return_value=(FakeKerasModel(), "keras"))
    def test_no_face_is_not_evaluated(self, _model, _detector):
        result = predict_face(make_png())
        self.assertEqual(result["status"], "no_face_detected")
        self.assertFalse(result["evaluated"])
        self.assertIsNone(result["prediction"])

    @patch("services.face_service._quality_warnings", return_value=[])
    @patch("services.face_service._detect_faces", return_value=[(20, 20, 100, 100)])
    @patch("services.face_service.get_face_model", return_value=(FakeKerasModel(), "keras"))
    def test_successful_face_inference(self, _model, _detector, _quality):
        result = predict_face(make_png())
        self.assertEqual(result["status"], "success")
        self.assertTrue(result["evaluated"])
        self.assertEqual(result["prediction"], "Happiness")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=5)
        self.assertTrue(result["fusion_eligible"])

    def test_low_confidence_face_is_excluded_from_fusion(self):
        result = fuse_multimodal_signals(
            text_result={
                "prediction": "Normal",
                "confidence": 0.8,
                "probabilities": {
                    "Normal": 0.8,
                    "Anxiety": 0.04,
                    "Stress": 0.04,
                    "Bipolar": 0.04,
                    "Personality Disorder": 0.04,
                    "Highly Depressed": 0.04,
                },
            },
            face_result={
                "evaluated": True,
                "fusion_eligible": False,
                "prediction": "Sadness",
                "confidence": 0.2,
                "probabilities": {"Sadness": 1.0},
            },
        )
        self.assertEqual(result["modalities_used"], ["text"])


if __name__ == "__main__":
    unittest.main()
