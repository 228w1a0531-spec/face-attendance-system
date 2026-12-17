from dataclasses import dataclass
import logging
from pathlib import Path
import threading
import cv2
import numpy as np
from django.conf import settings

logger = logging.getLogger("attendance")


@dataclass(frozen=True)
class QualityThresholds:
    min_image_side: int = 160
    min_face_size: int = 60
    min_blur_score: float = 50.0
    min_brightness: float = 30.0
    max_brightness: float = 230.0
    yunet_score_threshold: float = 0.70
    yunet_nms_threshold: float = 0.30

    @classmethod
    def from_system_settings(cls) -> "QualityThresholds":
        try:
            from attendance.models import SystemSettings

            cfg = SystemSettings.get_solo()
            return cls(
                min_image_side=cfg.min_image_side,
                min_face_size=cfg.min_face_size,
                min_blur_score=cfg.min_blur_score,
                min_brightness=cfg.min_brightness,
                max_brightness=cfg.max_brightness,
                yunet_score_threshold=settings.YUNET_SCORE_THRESHOLD,
                yunet_nms_threshold=settings.YUNET_NMS_THRESHOLD,
            )
        except Exception:
            return cls(
                min_image_side=settings.MIN_IMAGE_SIDE,
                min_face_size=settings.MIN_FACE_SIZE,
                min_blur_score=settings.MIN_BLUR_SCORE,
                min_brightness=settings.MIN_BRIGHTNESS,
                max_brightness=settings.MAX_BRIGHTNESS,
                yunet_score_threshold=settings.YUNET_SCORE_THRESHOLD,
                yunet_nms_threshold=settings.YUNET_NMS_THRESHOLD,
            )


class FaceValidationError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        faces_detected: int = 0,
        blur_score: float | None = None,
        brightness: float | None = None,
        face_width: int | None = None,
        face_height: int | None = None,
    ):
        super().__init__(message)
        self.faces_detected = faces_detected
        self.blur_score = blur_score
        self.brightness = brightness
        self.face_width = face_width
        self.face_height = face_height


def verify_detector_model(model_path: Path | None = None) -> Path:
    path = Path(model_path or settings.FACE_DETECTOR_MODEL)
    if path.exists() and path.stat().st_size > 0:
        return path
    if getattr(settings, "IS_VERCEL", False):
        import urllib.request

        fallback = Path("/tmp/face_attendance/models/face_detection_yunet_2023mar.onnx")
        if fallback.exists() and fallback.stat().st_size > 0:
            return fallback
        fallback.parent.mkdir(parents=True, exist_ok=True)
        url = (
            "https://github.com/opencv/opencv_zoo/raw/main/models/"
            "face_detection_yunet/face_detection_yunet_2023mar.onnx"
        )
        logger.info("Downloading YuNet model to %s for serverless runtime...", fallback)
        urllib.request.urlretrieve(url, fallback)
        if fallback.exists() and fallback.stat().st_size > 0:
            return fallback
    raise FileNotFoundError(
        f"YuNet model file not found at {path}. Run 'python manage.py download_face_models'."
    )


def make_thumbnail_data_url(image: np.ndarray, max_side: int = 160) -> str:
    """Encode a compact JPEG data URL for persistent DB thumbnail display in cloud deployments."""
    import base64

    if image is None or image.size == 0:
        return ""
    h, w = image.shape[:2]
    scale = min(1.0, max_side / float(max(h, w)))
    resized = (
        cv2.resize(image, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        if scale < 1.0
        else image
    )
    ok, buf = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


class FaceDetectionService:
    """Singleton wrapper around OpenCV YuNet face detector."""

    def __init__(self, model_path: Path | None = None):
        self.model_path = verify_detector_model(model_path)
        self._lock = threading.Lock()
        self.detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            (320, 320),
            float(settings.YUNET_SCORE_THRESHOLD),
            float(settings.YUNET_NMS_THRESHOLD),
            5000,
        )
        if self.detector is None:
            raise RuntimeError(f"Failed to initialize YuNet detector from {self.model_path}")
        logger.info("Loaded OpenCV YuNet face detector from %s", self.model_path)

    def detect_faces(self, image: np.ndarray) -> np.ndarray | None:
        if image is None or image.size == 0:
            return None
        h, w = image.shape[:2]
        with self._lock:
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(image)
        return faces

    def validate_single_face(
        self,
        image: np.ndarray,
        thresholds: QualityThresholds | None = None,
    ) -> tuple[np.ndarray, dict]:
        """Validate image quality and ensure exactly one usable face is detected."""
        cfg = thresholds or QualityThresholds.from_system_settings()
        if image is None or image.size == 0:
            raise FaceValidationError("Corrupted or unreadable image file.")

        h, w = image.shape[:2]
        if min(h, w) < cfg.min_image_side:
            raise FaceValidationError(
                f"Image resolution too small ({w}x{h}; minimum side {cfg.min_image_side}px)."
            )

        faces = self.detect_faces(image)
        if faces is None or len(faces) == 0:
            raise FaceValidationError("No detectable face found.", faces_detected=0)
        if len(faces) > 1:
            raise FaceValidationError(
                f"Multiple faces detected ({len(faces)} faces); expected exactly 1.",
                faces_detected=len(faces),
            )

        face = faces[0]
        x, y, fw, fh = [int(v) for v in face[:4]]
        det_conf = float(face[-1]) if len(face) >= 15 else 0.0

        if fw < cfg.min_face_size or fh < cfg.min_face_size:
            raise FaceValidationError(
                f"Face is too small ({fw}x{fh}px; minimum {cfg.min_face_size}x{cfg.min_face_size}px).",
                faces_detected=1,
                face_width=max(0, fw),
                face_height=max(0, fh),
            )

        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(w, x + fw), min(h, y + fh)
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            raise FaceValidationError(
                "Detected face bounding box lies outside the image.",
                faces_detected=1,
                face_width=fw,
                face_height=fh,
            )

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        # Normalize face crop to 112x112 so Laplacian variance is scale-invariant across webcam and phone resolutions.
        normalized_gray = cv2.resize(gray, (112, 112), interpolation=cv2.INTER_AREA)
        blur_score = float(cv2.Laplacian(normalized_gray, cv2.CV_64F).var())
        brightness = float(np.mean(gray))

        if blur_score < cfg.min_blur_score:
            raise FaceValidationError(
                f"Excessive blur detected (score {blur_score:.1f} < {cfg.min_blur_score:.1f}).",
                faces_detected=1,
                blur_score=blur_score,
                brightness=brightness,
                face_width=fw,
                face_height=fh,
            )
        if brightness < cfg.min_brightness:
            raise FaceValidationError(
                f"Image is too dark (brightness {brightness:.1f} < {cfg.min_brightness:.1f}).",
                faces_detected=1,
                blur_score=blur_score,
                brightness=brightness,
                face_width=fw,
                face_height=fh,
            )
        if brightness > cfg.max_brightness:
            raise FaceValidationError(
                f"Image is overexposed (brightness {brightness:.1f} > {cfg.max_brightness:.1f}).",
                faces_detected=1,
                blur_score=blur_score,
                brightness=brightness,
                face_width=fw,
                face_height=fh,
            )

        return face, {
            "faces_detected": 1,
            "detection_confidence": det_conf,
            "blur_score": blur_score,
            "brightness": brightness,
            "face_width": fw,
            "face_height": fh,
        }


_detector_instance: FaceDetectionService | None = None
_detector_init_lock = threading.Lock()


def get_face_detector() -> FaceDetectionService:
    global _detector_instance
    if _detector_instance is None:
        with _detector_init_lock:
            if _detector_instance is None:
                _detector_instance = FaceDetectionService()
    return _detector_instance


def reset_face_detector() -> None:
    global _detector_instance
    _detector_instance = None
