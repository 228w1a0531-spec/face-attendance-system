import numpy as np
from attendance.models import SystemSettings
from attendance.services.embedding_service import aggregate_embeddings
from attendance.services.face_detection import (
    FaceValidationError,
    QualityThresholds,
    get_face_detector,
)
from attendance.services.face_recognition import (
    FaceRecognitionService,
    get_face_recognizer,
)


class FaceEngine:
    """Compatibility facade delegating to YuNet detector, SFace recognizer, and embedding service."""

    @property
    def detector(self):
        return get_face_detector().detector

    @property
    def recognizer(self):
        return get_face_recognizer().recognizer

    def analyze_image(self, image: np.ndarray) -> tuple[np.ndarray, dict]:
        detector = get_face_detector()
        recognizer = get_face_recognizer()
        thresholds = QualityThresholds.from_system_settings()
        face_row, quality = detector.validate_single_face(image, thresholds=thresholds)
        embedding = recognizer.extract_embedding(image, face_row)
        return embedding, quality

    def average_embedding(self, images: list[np.ndarray]) -> tuple[list[float], list[dict]]:
        cfg = SystemSettings.get_solo()
        min_required = max(1, int(cfg.min_valid_samples_per_student))
        vectors: list[np.ndarray] = []
        metadata: list[dict] = []
        errors: list[str] = []

        for index, image in enumerate(images, start=1):
            try:
                vec, quality = self.analyze_image(image)
                vectors.append(vec)
                metadata.append(quality)
            except FaceValidationError as exc:
                errors.append(f"Image {index}: {exc}")

        if len(vectors) < min_required:
            details = "; ".join(errors[:3])
            raise ValueError(
                f"At least {min_required} valid image(s) required; only {len(vectors)} passed. {details}"
            )

        return aggregate_embeddings(vectors), metadata

    @staticmethod
    def cosine_similarity(a, b) -> float:
        return FaceRecognitionService.cosine_similarity(a, b)


def get_face_engine() -> FaceEngine:
    # Ensure both underlying singletons are initialized once and reused.
    get_face_detector()
    get_face_recognizer()
    return FaceEngine()
