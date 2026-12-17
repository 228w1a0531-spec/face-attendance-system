import logging
from pathlib import Path
import threading
import cv2
import numpy as np
from django.conf import settings

logger = logging.getLogger("attendance")


def verify_recognizer_model(model_path: Path | None = None) -> Path:
    path = Path(model_path or settings.FACE_RECOGNIZER_MODEL)
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(
            f"SFace model file not found at {path}. Run 'python manage.py download_face_models'."
        )
    return path


class FaceRecognitionService:
    """Singleton wrapper around OpenCV SFace alignCrop + feature extractor."""

    def __init__(self, model_path: Path | None = None):
        self.model_path = verify_recognizer_model(model_path)
        self._lock = threading.Lock()
        self.recognizer = cv2.FaceRecognizerSF.create(str(self.model_path), "")
        if self.recognizer is None:
            raise RuntimeError(f"Failed to initialize SFace recognizer from {self.model_path}")
        logger.info("Loaded OpenCV SFace face recognizer from %s", self.model_path)

    def extract_embedding(self, image: np.ndarray, face_row: np.ndarray) -> np.ndarray:
        """Align face using YuNet landmarks and return an L2-normalized SFace embedding."""
        with self._lock:
            aligned = self.recognizer.alignCrop(image, face_row)
            feature = self.recognizer.feature(aligned)
        vector = np.asarray(feature, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise ValueError("Extracted zero-norm SFace embedding.")
        return vector / norm

    @staticmethod
    def cosine_similarity(a, b) -> float:
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        return float(np.dot(va, vb) / denom) if denom else -1.0


_recognizer_instance: FaceRecognitionService | None = None
_recognizer_init_lock = threading.Lock()


def get_face_recognizer() -> FaceRecognitionService:
    global _recognizer_instance
    if _recognizer_instance is None:
        with _recognizer_init_lock:
            if _recognizer_instance is None:
                _recognizer_instance = FaceRecognitionService()
    return _recognizer_instance


def reset_face_recognizer() -> None:
    global _recognizer_instance
    _recognizer_instance = None
