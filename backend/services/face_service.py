import base64
import binascii
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "face_ferplus"
TFLITE_PATH = MODEL_DIR / "ferplus_v2_8class_float32.tflite"
KERAS_PATH = MODEL_DIR / "ferplus_v2_8class_best.keras"
LABELS_PATH = MODEL_DIR / "labels.txt"

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
ALLOWED_IMAGE_MIME_TYPES = {"image/jpeg", "image/png", "image/webp"}
MIN_IMAGE_SIDE = 48
FACE_SIZE = (160, 160)
MIN_FACE_FUSION_CONFIDENCE = 0.30

DEFAULT_EMOTIONS = [
    "Neutral",
    "Happiness",
    "Surprise",
    "Sadness",
    "Anger",
    "Disgust",
    "Fear",
    "Contempt",
]


def _load_labels() -> List[str]:
    if not LABELS_PATH.exists():
        return DEFAULT_EMOTIONS.copy()
    try:
        labels = [
            line.strip()
            for line in LABELS_PATH.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        return labels if len(labels) == 8 else DEFAULT_EMOTIONS.copy()
    except OSError:
        return DEFAULT_EMOTIONS.copy()


EMOTIONS = _load_labels()


class FaceInputError(ValueError):
    def __init__(self, message: str, status_code: int = 400):
        super().__init__(message)
        self.status_code = status_code


_tflite_interpreter = None
_keras_model = None
_model_load_attempted = False
_model_load_error: Optional[str] = None


def get_face_model():
    global _tflite_interpreter, _keras_model, _model_load_attempted, _model_load_error

    if _tflite_interpreter is not None:
        return _tflite_interpreter, "tflite"
    if _keras_model is not None:
        return _keras_model, "keras"
    if _model_load_attempted:
        return None, None

    _model_load_attempted = True
    errors: List[str] = []

    if not TFLITE_PATH.exists() and not KERAS_PATH.exists():
        _model_load_error = "No FERPlus model file was found."
        return None, None

    try:
        import tflite_runtime.interpreter as tflite

        if TFLITE_PATH.exists():
            _tflite_interpreter = tflite.Interpreter(model_path=str(TFLITE_PATH))
            _tflite_interpreter.allocate_tensors()
            print(f"[FaceService] Loaded TFLite model from {TFLITE_PATH}")
            return _tflite_interpreter, "tflite"
    except Exception as exc:
        errors.append(f"tflite-runtime: {exc}")

    try:
        import tensorflow as tf

        if TFLITE_PATH.exists():
            _tflite_interpreter = tf.lite.Interpreter(model_path=str(TFLITE_PATH))
            _tflite_interpreter.allocate_tensors()
            print(f"[FaceService] Loaded TFLite model through TensorFlow from {TFLITE_PATH}")
            return _tflite_interpreter, "tflite"
    except Exception as exc:
        errors.append(f"tensorflow-lite: {exc}")

    try:
        import tensorflow as tf

        if KERAS_PATH.exists():
            _keras_model = tf.keras.models.load_model(str(KERAS_PATH), compile=False)
            print(f"[FaceService] Loaded Keras model from {KERAS_PATH}")
            return _keras_model, "keras"
    except Exception as exc:
        errors.append(f"keras: {exc}")

    _model_load_error = "; ".join(errors) or "FERPlus model could not be loaded."
    print(f"[FaceService] Model unavailable: {_model_load_error}")
    return None, None


def get_face_model_status(load_model: bool = True) -> Dict[str, Any]:
    if load_model:
        model, model_type = get_face_model()
    elif _tflite_interpreter is not None:
        model, model_type = _tflite_interpreter, "tflite"
    elif _keras_model is not None:
        model, model_type = _keras_model, "keras"
    else:
        model, model_type = None, None

    return {
        "ready": model is not None,
        "model_type": model_type,
        "tflite_model_present": TFLITE_PATH.exists(),
        "keras_model_present": KERAS_PATH.exists(),
        "error": None if model is not None else _model_load_error,
    }


def _decode_image_input(image_input):
    from PIL import Image, ImageOps, UnidentifiedImageError

    if isinstance(image_input, str):
        if image_input.startswith("data:"):
            try:
                header, encoded = image_input.split(",", 1)
            except ValueError as exc:
                raise FaceInputError("Malformed image data URL.") from exc

            mime_type = header[5:].split(";", 1)[0].lower()
            if mime_type not in ALLOWED_IMAGE_MIME_TYPES or ";base64" not in header.lower():
                raise FaceInputError("Only base64-encoded JPEG, PNG, or WebP images are accepted.")
            if len(encoded) > ((MAX_IMAGE_BYTES * 4) // 3) + 8:
                raise FaceInputError("Image exceeds the 5 MB upload limit.", status_code=413)
            try:
                image_bytes = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise FaceInputError("Image contains invalid base64 data.") from exc
        else:
            image_path = Path(image_input)
            if not image_path.is_file():
                raise FaceInputError("Image path does not exist.")
            if image_path.stat().st_size > MAX_IMAGE_BYTES:
                raise FaceInputError("Image exceeds the 5 MB upload limit.", status_code=413)
            image_bytes = image_path.read_bytes()
    elif isinstance(image_input, (bytes, bytearray)):
        image_bytes = bytes(image_input)
    elif isinstance(image_input, Image.Image):
        image = ImageOps.exif_transpose(image_input).convert("RGB")
        if min(image.size) < MIN_IMAGE_SIDE:
            raise FaceInputError("Image is too small for facial analysis.")
        return image
    else:
        raise FaceInputError("Unsupported image input format.")

    if not image_bytes:
        raise FaceInputError("Image is empty.")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise FaceInputError("Image exceeds the 5 MB upload limit.", status_code=413)

    try:
        image = Image.open(io.BytesIO(image_bytes))
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise FaceInputError("Uploaded file is not a valid image.") from exc

    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise FaceInputError("Image dimensions are too large.", status_code=413)
    try:
        image.load()
    except (OSError, ValueError) as exc:
        raise FaceInputError("Uploaded file is not a valid image.") from exc

    if (image.format or "").upper() not in ALLOWED_IMAGE_FORMATS:
        raise FaceInputError("Only JPEG, PNG, or WebP images are accepted.")

    image = ImageOps.exif_transpose(image).convert("RGB")
    if min(image.size) < MIN_IMAGE_SIDE:
        raise FaceInputError("Image is too small for facial analysis.")
    return image


def _detect_faces(rgb_array) -> List[Tuple[int, int, int, int]]:
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is required for face detection. Install backend requirements."
        ) from exc

    gray = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2GRAY)
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade_path))
    if detector.empty():
        raise RuntimeError("OpenCV face detector could not be initialized.")

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(48, 48),
        flags=cv2.CASCADE_SCALE_IMAGE,
    )
    return [tuple(int(value) for value in face) for face in faces]


def _crop_primary_face(image, faces: List[Tuple[int, int, int, int]]):
    primary = max(faces, key=lambda box: box[2] * box[3])
    x, y, width, height = primary
    margin_x = int(width * 0.18)
    margin_y = int(height * 0.18)
    left = max(0, x - margin_x)
    top = max(0, y - margin_y)
    right = min(image.width, x + width + margin_x)
    bottom = min(image.height, y + height + margin_y)
    return image.crop((left, top, right, bottom)), primary


def _quality_warnings(face_rgb_array) -> List[str]:
    import cv2
    import numpy as np

    gray = cv2.cvtColor(face_rgb_array, cv2.COLOR_RGB2GRAY)
    warnings: List[str] = []
    mean_brightness = float(np.mean(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if mean_brightness < 35:
        warnings.append("The detected face is very dark; confidence may be unreliable.")
    elif mean_brightness > 225:
        warnings.append("The detected face is overexposed; confidence may be unreliable.")
    if blur_score < 35:
        warnings.append("The detected face appears blurred; confidence may be unreliable.")
    return warnings


def preprocess_image(image_input):
    from PIL import Image
    import numpy as np

    image = _decode_image_input(image_input)
    rgb_array = np.asarray(image, dtype=np.uint8)
    faces = _detect_faces(rgb_array)
    if not faces:
        return None, {
            "face_detected": False,
            "faces_detected": 0,
            "warnings": ["No clear frontal face was detected."],
        }

    face_image, face_box = _crop_primary_face(image, faces)
    face_image = face_image.resize(FACE_SIZE, resample=Image.Resampling.BILINEAR)
    face_array = np.asarray(face_image, dtype=np.float32)
    face_array = np.clip(face_array, 0.0, 255.0)

    metadata = {
        "face_detected": True,
        "faces_detected": len(faces),
        "selected_face_box": list(face_box),
        "warnings": _quality_warnings(face_array.astype(np.uint8)),
    }
    if len(faces) > 1:
        metadata["warnings"].append(
            "Multiple faces were detected; only the largest face was analyzed."
        )

    return np.expand_dims(face_array, axis=0), metadata


def _run_tflite_inference(model, processed_image):
    import numpy as np

    input_details = model.get_input_details()
    output_details = model.get_output_details()
    input_info = input_details[0]
    expected_shape = tuple(int(value) for value in input_info["shape"])
    if expected_shape != tuple(processed_image.shape):
        raise RuntimeError(
            f"FERPlus input shape mismatch: expected {expected_shape}, got {processed_image.shape}."
        )

    tensor = processed_image.astype(input_info["dtype"], copy=False)
    model.set_tensor(input_info["index"], tensor)
    model.invoke()
    return np.asarray(model.get_tensor(output_details[0]["index"])[0], dtype=np.float32)


def predict_face(image_input):
    import numpy as np

    if image_input is None:
        raise FaceInputError("No image was provided.")

    decoded_image = _decode_image_input(image_input)
    model, model_type = get_face_model()
    if model is None:
        return {
            "status": "unavailable",
            "available": False,
            "evaluated": False,
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            "error": _model_load_error or "FERPlus model is unavailable.",
        }

    processed_image, metadata = preprocess_image(decoded_image)
    if processed_image is None:
        return {
            "status": "no_face_detected",
            "available": True,
            "evaluated": False,
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            **metadata,
        }

    try:
        if model_type == "tflite":
            probabilities_array = _run_tflite_inference(model, processed_image)
        else:
            probabilities_array = np.asarray(
                model.predict(processed_image, verbose=0)[0], dtype=np.float32
            )
    except Exception as exc:
        return {
            "status": "inference_error",
            "available": True,
            "evaluated": False,
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            "error": f"Facial inference failed: {exc}",
            **metadata,
        }

    if probabilities_array.size != len(EMOTIONS):
        return {
            "status": "inference_error",
            "available": True,
            "evaluated": False,
            "prediction": None,
            "confidence": None,
            "probabilities": {},
            "error": "FERPlus output class count does not match the configured labels.",
            **metadata,
        }

    if (
        not np.all(np.isfinite(probabilities_array))
        or np.min(probabilities_array) < 0
        or not 0.98 <= float(np.sum(probabilities_array)) <= 1.02
    ):
        shifted = probabilities_array - np.max(probabilities_array)
        exp_values = np.exp(shifted)
        probabilities_array = exp_values / np.sum(exp_values)
    else:
        probabilities_array = probabilities_array / np.sum(probabilities_array)

    prediction_index = int(np.argmax(probabilities_array))
    confidence = float(probabilities_array[prediction_index])
    fusion_eligible = confidence >= MIN_FACE_FUSION_CONFIDENCE
    if not fusion_eligible:
        metadata["warnings"].append(
            "Facial confidence is too low for this result to influence the fused assessment."
        )
    probabilities = {
        EMOTIONS[index]: float(probabilities_array[index])
        for index in range(len(EMOTIONS))
    }

    return {
        "status": "success",
        "available": True,
        "evaluated": True,
        "prediction": EMOTIONS[prediction_index],
        "confidence": confidence,
        "probabilities": probabilities,
        "model_type": model_type,
        "fusion_eligible": fusion_eligible,
        **metadata,
    }
