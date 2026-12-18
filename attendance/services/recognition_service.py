from collections import deque
from dataclasses import dataclass
import logging
import threading
import time
import numpy as np
from django.utils import timezone
from attendance.models import Student, SystemSettings, UnknownDetectionLog
from attendance.services.attendance_service import record_bus_attendance
from attendance.services.face_detection import get_face_detector
from attendance.services.face_recognition import get_face_recognizer

logger = logging.getLogger("attendance")


@dataclass
class FaceRecognitionResult:
    bbox: tuple[int, int, int, int]
    status: str  # "RECOGNIZED", "CONFIRMING", "UNKNOWN"
    student_id: str | None = None
    student_name: str | None = None
    similarity: float = 0.0
    threshold: float = 0.40
    attendance_marked: bool = False
    consecutive_hits: int = 0
    required_hits: int = 3
    bus_event: str = ""
    current_bus_status: str = ""
    wait_seconds: int = 0


class TemporalConsistencyTracker:
    """Requires multiple consecutive frame matches before confirming a student's attendance."""

    def __init__(self, required_frames: int = 3, window_seconds: float = 4.0):
        self.required_frames = max(1, int(required_frames))
        self.window_seconds = window_seconds
        self._history: deque[tuple[int | None, float]] = deque(maxlen=max(5, self.required_frames * 2))

    def observe(self, student_pk: int | None, now: float | None = None) -> tuple[bool, int]:
        ts = now if now is not None else time.monotonic()
        # Prune stale observations outside window
        while self._history and (ts - self._history[0][1]) > self.window_seconds:
            self._history.popleft()

        self._history.append((student_pk, ts))
        if student_pk is None:
            return False, 0

        consecutive = 0
        for sid, _ in reversed(self._history):
            if sid == student_pk:
                consecutive += 1
            else:
                break
        return consecutive >= self.required_frames, consecutive


class LiveRecognitionService:
    """Recognizes faces in live frames using cached student embeddings and temporal consistency."""

    def __init__(self, cache_ttl_seconds: float = 10.0):
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cache_loaded_at = 0.0
        self._students: list[Student] = []
        self._embedding_matrix: np.ndarray | None = None
        self._last_attendance_attempt: dict[int, float] = {}
        self._last_unknown_log_at: float = 0.0
        self._lock = threading.Lock()
        self._tracker = TemporalConsistencyTracker()
        self.latest_status: dict = {
            "updated_at": None,
            "faces_detected": 0,
            "detections": [],
        }

    def invalidate_cache(self) -> None:
        self._cache_loaded_at = 0.0

    def _refresh_student_cache(self) -> None:
        now = time.monotonic()
        if (now - self._cache_loaded_at) < self.cache_ttl_seconds and self._embedding_matrix is not None:
            return
        students = list(
            Student.objects.filter(is_active=True).exclude(embedding__isnull=True).order_by("student_id")
        )
        valid_students: list[Student] = []
        vectors: list[np.ndarray] = []
        for s in students:
            if s.embedding:
                vec = np.asarray(s.embedding, dtype=np.float32)
                norm = float(np.linalg.norm(vec))
                if norm > 0:
                    vectors.append(vec / norm)
                    valid_students.append(s)
        self._students = valid_students
        self._embedding_matrix = np.vstack(vectors) if vectors else np.empty((0, 128), dtype=np.float32)
        self._cache_loaded_at = now

    def match_embedding(self, embedding: np.ndarray) -> tuple[Student | None, float]:
        self._refresh_student_cache()
        if self._embedding_matrix is None or self._embedding_matrix.shape[0] == 0:
            return None, -1.0
        scores = self._embedding_matrix @ embedding.astype(np.float32)
        best_idx = int(np.argmax(scores))
        return self._students[best_idx], float(scores[best_idx])

    def process_frame(self, frame: np.ndarray, *, persist: bool = True) -> list[FaceRecognitionResult]:
        detector = get_face_detector()
        recognizer = get_face_recognizer()
        cfg = SystemSettings.get_solo()
        threshold = float(cfg.face_match_threshold)
        cooldown = max(1, int(cfg.recognition_cooldown_seconds))

        faces = detector.detect_faces(frame)
        results: list[FaceRecognitionResult] = []

        with self._lock:
            self._tracker.required_frames = max(1, int(cfg.temporal_consistency_frames))
            now = time.monotonic()

            if faces is None or len(faces) == 0:
                self._tracker.observe(None, now=now)
                self.latest_status = {
                    "updated_at": timezone.localtime().strftime("%H:%M:%S"),
                    "faces_detected": 0,
                    "detections": [],
                }
                return results

            for face in faces:
                x, y, bw, bh = [int(v) for v in face[:4]]
                embedding = recognizer.extract_embedding(frame, face)
                best_student, best_score = self.match_embedding(embedding)

                if best_student is not None and best_score >= threshold:
                    confirmed, hits = self._tracker.observe(best_student.pk, now=now)
                    marked = False
                    bus_event = ""
                    current_bus_status = ""
                    wait_seconds = 0
                    if confirmed:
                        status = "RECOGNIZED"
                        if persist and (now - self._last_attendance_attempt.get(best_student.pk, 0.0)) >= cooldown:
                            outcome = record_bus_attendance(best_student, confidence=best_score)
                            marked = outcome.created
                            bus_event = outcome.bus_event
                            current_bus_status = outcome.current_bus_status
                            wait_seconds = outcome.wait_seconds
                            self._last_attendance_attempt[best_student.pk] = now
                    else:
                        status = "CONFIRMING"

                    results.append(
                        FaceRecognitionResult(
                            bbox=(x, y, bw, bh),
                            status=status,
                            student_id=best_student.student_id,
                            student_name=best_student.full_name,
                            similarity=best_score,
                            threshold=threshold,
                            attendance_marked=marked,
                            consecutive_hits=hits,
                            required_hits=self._tracker.required_frames,
                            bus_event=bus_event,
                            current_bus_status=current_bus_status,
                            wait_seconds=wait_seconds,
                        )
                    )
                else:
                    self._tracker.observe(None, now=now)
                    if persist and (now - self._last_unknown_log_at) >= cooldown:
                        UnknownDetectionLog.objects.create(
                            best_candidate=best_student,
                            best_similarity=round(float(best_score), 4) if best_score > -1.0 else 0.0,
                            threshold_used=threshold,
                            camera_index=cfg.camera_index,
                        )
                        self._last_unknown_log_at = now

                    results.append(
                        FaceRecognitionResult(
                            bbox=(x, y, bw, bh),
                            status="UNKNOWN",
                            similarity=max(0.0, float(best_score)),
                            threshold=threshold,
                            required_hits=self._tracker.required_frames,
                        )
                    )

            self.latest_status = {
                "updated_at": timezone.localtime().strftime("%H:%M:%S"),
                "faces_detected": len(results),
                "detections": [
                    {
                        "status": r.status,
                        "student_id": r.student_id or "-",
                        "student_name": r.student_name or "Unknown Person",
                        "similarity": round(r.similarity, 3),
                        "threshold": round(r.threshold, 3),
                        "attendance_marked": r.attendance_marked,
                        "consecutive_hits": r.consecutive_hits,
                        "required_hits": r.required_hits,
                        "bus_event": r.bus_event,
                        "current_bus_status": r.current_bus_status,
                        "wait_seconds": r.wait_seconds,
                    }
                    for r in results
                ],
            }
        return results


_live_service: LiveRecognitionService | None = None


def get_live_recognition_service() -> LiveRecognitionService:
    global _live_service
    if _live_service is None:
        _live_service = LiveRecognitionService()
    return _live_service
