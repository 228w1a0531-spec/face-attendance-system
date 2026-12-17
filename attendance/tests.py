import csv
from pathlib import Path
import tempfile
from unittest.mock import MagicMock, patch
import cv2
import numpy as np
from django.contrib.auth import get_user_model
from django.core import mail
from django.test import TestCase, override_settings
from django.urls import reverse
from django.utils import timezone

from attendance.models import (
    Attendance,
    DatasetImageResult,
    DatasetProcessingRun,
    EmailLog,
    FaceSample,
    Student,
    SystemSettings,
    UnknownDetectionLog,
)
from attendance.services.attendance_service import mark_attendance
from attendance.services.dataset_processor import DatasetProcessor, import_mapped_students
from attendance.services.embedding_service import (
    aggregate_embeddings,
    calibrate_similarity_threshold,
    rebuild_student_embedding,
)
from attendance.services.email_service import retry_email_log
from attendance.services.face_detection import FaceDetectionService, FaceValidationError, QualityThresholds
from attendance.services.face_recognition import FaceRecognitionService
from attendance.services.recognition_service import LiveRecognitionService, TemporalConsistencyTracker
from attendance.student_mapping import STUDENT_DATASET_MAPPING, resolve_student_mapping


def _make_sharp_gray_or_bgr_image(width: int = 300, height: int = 300, brightness: int = 128) -> np.ndarray:
    rng = np.random.default_rng(42)
    base = np.full((height, width, 3), brightness, dtype=np.int16)
    noise = rng.integers(-35, 36, size=(height, width, 3), dtype=np.int16)
    return np.clip(base + noise, 0, 255).astype(np.uint8)


def _write_test_image(path: Path, width: int = 240, height: int = 240, brightness: int = 130) -> None:
    img = _make_sharp_gray_or_bgr_image(width=width, height=height, brightness=brightness)
    ext = path.suffix.lower()
    ok, buf = cv2.imencode(ext if ext != ".jpeg" else ".jpg", img)
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    path.write_bytes(buf.tobytes())


class StudentMappingTests(TestCase):
    def test_all_14_students_mapped_and_studnet_typo_supported(self):
        self.assertEqual(len(STUDENT_DATASET_MAPPING), 14)
        self.assertEqual(resolve_student_mapping("student 1").student_id, "2005")
        self.assertEqual(resolve_student_mapping("student 6").student_name, "m.gopi")
        self.assertEqual(resolve_student_mapping("student 9").student_id, "2010")
        self.assertEqual(resolve_student_mapping("studnet 9").student_id, "2010")
        self.assertEqual(resolve_student_mapping("studnet 9").student_name, "Naveen Rao")
        self.assertEqual(resolve_student_mapping("student 14").email, "anji@gmail.com")

    def test_import_mapped_students_is_idempotent(self):
        first = import_mapped_students()
        self.assertEqual(first["created"], 14)
        second = import_mapped_students()
        self.assertEqual(second["created"], 0)
        self.assertEqual(Student.objects.count(), 14)


class ImageValidationAndDetectionTests(TestCase):
    def _build_mock_detector(self, faces_return):
        service = object.__new__(FaceDetectionService)
        service._lock = MagicMock()
        service._lock.__enter__ = MagicMock(return_value=None)
        service._lock.__exit__ = MagicMock(return_value=False)
        detector_mock = MagicMock()
        detector_mock.detect.return_value = (1, faces_return)
        service.detector = detector_mock
        return service

    def test_rejects_no_face(self):
        service = self._build_mock_detector(None)
        img = _make_sharp_gray_or_bgr_image()
        with self.assertRaises(FaceValidationError) as ctx:
            service.validate_single_face(img, QualityThresholds())
        self.assertIn("No detectable face", str(ctx.exception))

    def test_rejects_multiple_faces(self):
        faces = np.array([[40, 40, 100, 100, 0.95], [150, 40, 100, 100, 0.92]], dtype=np.float32)
        service = self._build_mock_detector(faces)
        img = _make_sharp_gray_or_bgr_image()
        with self.assertRaises(FaceValidationError) as ctx:
            service.validate_single_face(img, QualityThresholds())
        self.assertEqual(ctx.exception.faces_detected, 2)
        self.assertIn("Multiple faces", str(ctx.exception))

    def test_rejects_small_face(self):
        faces = np.array([[50, 50, 30, 30, 0.95]], dtype=np.float32)
        service = self._build_mock_detector(faces)
        img = _make_sharp_gray_or_bgr_image()
        with self.assertRaises(FaceValidationError) as ctx:
            service.validate_single_face(img, QualityThresholds(min_face_size=60))
        self.assertIn("too small", str(ctx.exception))

    def test_rejects_excessive_blur(self):
        faces = np.array([[40, 40, 120, 120, 0.95]], dtype=np.float32)
        service = self._build_mock_detector(faces)
        uniform_blurry = np.full((300, 300, 3), 120, dtype=np.uint8)
        with self.assertRaises(FaceValidationError) as ctx:
            service.validate_single_face(uniform_blurry, QualityThresholds(min_blur_score=25.0))
        self.assertIn("blur", str(ctx.exception).lower())

    def test_rejects_dark_and_overexposed_images(self):
        faces = np.array([[40, 40, 120, 120, 0.95]], dtype=np.float32)
        service = self._build_mock_detector(faces)

        dark_img = _make_sharp_gray_or_bgr_image(brightness=10)
        with self.assertRaises(FaceValidationError) as ctx_dark:
            service.validate_single_face(dark_img, QualityThresholds(min_blur_score=1.0, min_brightness=30.0))
        self.assertIn("dark", str(ctx_dark.exception).lower())

        bright_img = _make_sharp_gray_or_bgr_image(brightness=250)
        with self.assertRaises(FaceValidationError) as ctx_bright:
            service.validate_single_face(bright_img, QualityThresholds(min_blur_score=1.0, max_brightness=230.0))
        self.assertIn("overexposed", str(ctx_bright.exception).lower())

    def test_accepts_valid_face(self):
        faces = np.array([[40, 40, 120, 120, 0.95]], dtype=np.float32)
        service = self._build_mock_detector(faces)
        img = _make_sharp_gray_or_bgr_image(brightness=128)
        face_row, quality = service.validate_single_face(img, QualityThresholds())
        self.assertEqual(quality["faces_detected"], 1)
        self.assertEqual(quality["face_width"], 120)
        self.assertEqual(len(face_row), 5)


class EmbeddingAndCalibrationTests(TestCase):
    def test_embedding_extraction_and_aggregation(self):
        rec_service = object.__new__(FaceRecognitionService)
        rec_service._lock = MagicMock()
        rec_service._lock.__enter__ = MagicMock(return_value=None)
        rec_service._lock.__exit__ = MagicMock(return_value=False)
        recognizer_mock = MagicMock()
        recognizer_mock.alignCrop.return_value = np.zeros((112, 112, 3), dtype=np.uint8)
        recognizer_mock.feature.return_value = np.array([[3.0, 4.0] + [0.0] * 126], dtype=np.float32)
        rec_service.recognizer = recognizer_mock

        vec = rec_service.extract_embedding(np.zeros((200, 200, 3), dtype=np.uint8), np.zeros(15))
        self.assertAlmostEqual(float(np.linalg.norm(vec)), 1.0, places=5)
        self.assertAlmostEqual(float(vec[0]), 0.6, places=5)
        self.assertAlmostEqual(float(vec[1]), 0.8, places=5)

        agg = aggregate_embeddings([vec, vec])
        self.assertAlmostEqual(float(np.linalg.norm(agg)), 1.0, places=5)

    def test_calibration_and_rebuild_student_embedding(self):
        s1 = Student.objects.create(student_id="2005", full_name="Arjun Kumar", email="arjun2005@example.com")
        s2 = Student.objects.create(student_id="2006", full_name="Priya Sharma", email="priya2006@example.com")
        v1a = np.array([1.0, 0.0] + [0.0] * 126, dtype=np.float32)
        v1b = np.array([0.98, 0.199] + [0.0] * 126, dtype=np.float32)
        v2a = np.array([0.0, 1.0] + [0.0] * 126, dtype=np.float32)
        v2b = np.array([0.1, 0.995] + [0.0] * 126, dtype=np.float32)

        for v in (v1a, v1b):
            FaceSample.objects.create(student=s1, embedding=v.tolist(), blur_score=50, brightness=120, face_width=100, face_height=100)
        for v in (v2a, v2b):
            FaceSample.objects.create(student=s2, embedding=v.tolist(), blur_score=50, brightness=120, face_width=100, face_height=100)

        rebuild_student_embedding(s1)
        rebuild_student_embedding(s2)
        s1.refresh_from_db()
        self.assertEqual(s1.valid_sample_count, 2)
        self.assertIsNotNone(s1.embedding)

        summary = calibrate_similarity_threshold(save=True)
        self.assertEqual(summary["enrolled_students_evaluated"], 2)
        self.assertGreater(summary["genuine_mean"], summary["impostor_mean"])
        cfg = SystemSettings.get_solo()
        self.assertEqual(cfg.face_match_threshold, summary["recommended_threshold"])


class DatasetProcessorTests(TestCase):
    def test_scan_supports_all_extensions_and_studnet_9_and_resume_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_dir = tmp_path / "student dataset"
            media_dir = tmp_path / "media"
            reports_dir = tmp_path / "reports"
            (dataset_dir / "student 1").mkdir(parents=True)
            (dataset_dir / "studnet 9").mkdir(parents=True)

            _write_test_image(dataset_dir / "student 1" / "a.jpg")
            _write_test_image(dataset_dir / "student 1" / "b.png")
            _write_test_image(dataset_dir / "student 1" / "c.bmp")
            _write_test_image(dataset_dir / "student 1" / "d.webp")
            (dataset_dir / "student 1" / "bad.jpeg").write_bytes(b"not-an-image")
            (dataset_dir / "student 1" / "ignore.txt").write_text("notes", encoding="utf-8")
            _write_test_image(dataset_dir / "studnet 9" / "n1.jpeg")

            fake_detector = MagicMock()
            fake_detector.validate_single_face.return_value = (
                np.array([10, 10, 80, 80, 0.99], dtype=np.float32),
                {"faces_detected": 1, "detection_confidence": 0.99, "blur_score": 80.0, "brightness": 125.0, "face_width": 80, "face_height": 80},
            )
            fake_recognizer = MagicMock()
            fake_recognizer.extract_embedding.return_value = np.array([1.0] + [0.0] * 127, dtype=np.float32)

            with override_settings(MEDIA_ROOT=media_dir, REPORTS_ROOT=reports_dir):
                with (
                    patch("attendance.services.dataset_processor.verify_detector_model"),
                    patch("attendance.services.dataset_processor.verify_recognizer_model"),
                    patch("attendance.services.dataset_processor.get_face_detector", return_value=fake_detector),
                    patch("attendance.services.dataset_processor.get_face_recognizer", return_value=fake_recognizer),
                ):
                    processor = DatasetProcessor(dataset_dir=dataset_dir)
                    folders = processor.scan_folders()
                    self.assertEqual(len(folders), 2)
                    self.assertEqual(len(folders[0].image_paths), 5)  # jpg, png, bmp, webp, bad.jpeg

                    # Simulate an interrupted run that already recorded a.jpg
                    interrupted_run = DatasetProcessingRun.objects.create(
                        dataset_path=str(dataset_dir.resolve()),
                        status="INTERRUPTED",
                    )
                    s1 = Student.objects.get(student_id="2005")
                    DatasetImageResult.objects.create(
                        run=interrupted_run,
                        student=s1,
                        folder_name="student 1",
                        filename="a.jpg",
                        file_path=str((dataset_dir / "student 1" / "a.jpg").resolve()),
                        status="VALID",
                        faces_detected=1,
                    )

                    resumed_run = processor.process(resume=True)
                    self.assertEqual(resumed_run.pk, interrupted_run.pk)
                    self.assertEqual(resumed_run.status, "COMPLETED")
                    self.assertEqual(resumed_run.total_images_discovered, 6)
                    self.assertEqual(resumed_run.total_valid_images, 5)
                    self.assertEqual(resumed_run.total_rejected_images, 1)

                    rejected = resumed_run.image_results.get(status="REJECTED")
                    self.assertEqual(rejected.filename, "bad.jpeg")
                    self.assertIn("could not be decoded", rejected.rejection_reason.lower())

                    # Verify CSV report generated
                    csv_path = Path(resumed_run.report_csv_path)
                    self.assertTrue(csv_path.exists())
                    with csv_path.open("r", encoding="utf-8") as fh:
                        rows = list(csv.reader(fh))
                    self.assertTrue(any("bad.jpeg" in r for r in rows))

                    # Verify studnet 9 enrolled Naveen Rao
                    s9 = Student.objects.get(student_id="2010")
                    self.assertIsNotNone(s9.embedding)
                    self.assertEqual(s9.valid_sample_count, 1)


class RecognitionAttendanceAndEmailTests(TestCase):
    def setUp(self):
        self.student = Student.objects.create(
            student_id="2001",
            full_name="m.gopi",
            email="gopi@gmail.com",
            embedding=([1.0] + [0.0] * 127),
            valid_sample_count=3,
        )
        cfg = SystemSettings.get_solo()
        cfg.face_match_threshold = 0.50
        cfg.temporal_consistency_frames = 3
        cfg.recognition_cooldown_seconds = 1
        cfg.save()

    def test_temporal_consistency_and_unknown_face_handling(self):
        tracker = TemporalConsistencyTracker(required_frames=3)
        self.assertEqual(tracker.observe(self.student.pk, now=1.0), (False, 1))
        self.assertEqual(tracker.observe(self.student.pk, now=1.2), (False, 2))
        self.assertEqual(tracker.observe(self.student.pk, now=1.4), (True, 3))
        self.assertEqual(tracker.observe(None, now=1.6), (False, 0))

        fake_detector = MagicMock()
        fake_detector.detect_faces.return_value = np.array([[10, 10, 90, 90, 0.99]], dtype=np.float32)
        fake_recognizer = MagicMock()
        # Orthogonal embedding -> similarity 0.0 -> Unknown Person
        fake_recognizer.extract_embedding.return_value = np.array([0.0, 1.0] + [0.0] * 126, dtype=np.float32)

        with (
            patch("attendance.services.recognition_service.get_face_detector", return_value=fake_detector),
            patch("attendance.services.recognition_service.get_face_recognizer", return_value=fake_recognizer),
        ):
            service = LiveRecognitionService()
            results = service.process_frame(np.zeros((240, 240, 3), dtype=np.uint8), persist=True)
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0].status, "UNKNOWN")
            self.assertEqual(Attendance.objects.count(), 0)
            self.assertEqual(UnknownDetectionLog.objects.count(), 1)

    def test_duplicate_attendance_prevention_and_email_delivery_and_retry(self):
        with override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend"):
            rec1, created1 = mark_attendance(self.student, confidence=0.82)
            rec2, created2 = mark_attendance(self.student, confidence=0.85)
            self.assertTrue(created1)
            self.assertFalse(created2)
            self.assertEqual(Attendance.objects.filter(student=self.student, date=timezone.localdate()).count(), 1)
            self.assertEqual(len(mail.outbox), 1)
            self.assertEqual(mail.outbox[0].subject, "Attendance Marked Successfully")
            self.assertIn("m.gopi", mail.outbox[0].body)
            self.assertIn("2001", mail.outbox[0].body)
            self.assertTrue(rec1.email_sent)
            self.assertEqual(EmailLog.objects.filter(status="SENT").count(), 1)

    def test_email_failure_preserves_attendance_and_allows_retry(self):
        s2 = Student.objects.create(
            student_id="2000",
            full_name="s.gopi",
            email="sgopi@gmail.com",
            embedding=([0.0, 1.0] + [0.0] * 126),
        )
        with patch("attendance.services.email_service.send_mail", side_effect=RuntimeError("SMTP unreachable")):
            rec, created = mark_attendance(s2, confidence=0.77)
        self.assertTrue(created)
        self.assertFalse(rec.email_sent)
        self.assertEqual(Attendance.objects.filter(student=s2).count(), 1)
        log = EmailLog.objects.get(attendance=rec)
        self.assertEqual(log.status, "FAILED")
        self.assertIn("SMTP unreachable", log.error_message)

        with override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend"):
            retried = retry_email_log(log)
        self.assertEqual(retried.status, "SENT")
        rec.refresh_from_db()
        self.assertTrue(rec.email_sent)


class DashboardSecurityAndBiometricDeletionTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user(username="admin", password="StrongPassword123!")
        self.student = Student.objects.create(
            student_id="2002",
            full_name="ravi",
            email="ravi@gmail.com",
            embedding=([1.0] + [0.0] * 127),
            valid_sample_count=1,
        )
        FaceSample.objects.create(
            student=self.student,
            embedding=([1.0] + [0.0] * 127),
            blur_score=60.0,
            brightness=130.0,
            face_width=90,
            face_height=90,
        )

    def test_pages_require_authentication(self):
        for name in ("dashboard", "student_list", "dataset_enrollment", "dataset_report", "camera", "attendance_list", "attendance_reports", "email_logs", "system_settings"):
            resp = self.client.get(reverse(name))
            self.assertEqual(resp.status_code, 302)
            self.assertIn("/login/", resp["Location"])

    def test_authenticated_dashboard_and_biometric_deletion(self):
        self.client.login(username="admin", password="StrongPassword123!")
        self.assertEqual(self.client.get(reverse("dashboard")).status_code, 200)
        resp = self.client.post(reverse("delete_student_biometrics", args=[self.student.pk]))
        self.assertEqual(resp.status_code, 302)
        self.student.refresh_from_db()
        self.assertIsNone(self.student.embedding)
        self.assertEqual(self.student.valid_sample_count, 0)
        self.assertEqual(FaceSample.objects.filter(student=self.student).count(), 0)


class NewPersonBrowserApiAndPwaTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user(username="admin", password="StrongPassword123!")
        self.client.login(username="admin", password="StrongPassword123!")
        cfg = SystemSettings.get_solo()
        cfg.face_match_threshold = 0.50
        cfg.temporal_consistency_frames = 2
        cfg.recognition_cooldown_seconds = 1
        cfg.save()

    def test_pwa_manifest_and_service_worker(self):
        manifest_resp = self.client.get(reverse("pwa_manifest"))
        self.assertEqual(manifest_resp.status_code, 200)
        data = manifest_resp.json()
        self.assertEqual(data["display"], "standalone")
        self.assertEqual(len(data["icons"]), 2)

        sw_resp = self.client.get(reverse("pwa_sw"))
        self.assertEqual(sw_resp.status_code, 200)
        self.assertIn(b"face-attend-shell", sw_resp.content)

    def test_register_new_person_and_recognize_via_browser_api(self):
        from django.core.files.uploadedfile import SimpleUploadedFile

        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "new_person.jpg"
            _write_test_image(img_path, width=260, height=260, brightness=135)
            img_bytes = img_path.read_bytes()

            fake_detector = MagicMock()
            fake_detector.validate_single_face.return_value = (
                np.array([20, 20, 120, 120, 0.99], dtype=np.float32),
                {"faces_detected": 1, "detection_confidence": 0.99, "blur_score": 110.0, "brightness": 135.0, "face_width": 120, "face_height": 120},
            )
            fake_detector.detect_faces.return_value = np.array([[20, 20, 120, 120, 0.99]], dtype=np.float32)

            person_vec = np.array([0.0, 0.0, 1.0] + [0.0] * 125, dtype=np.float32)
            fake_recognizer = MagicMock()
            fake_recognizer.extract_embedding.return_value = person_vec

            with override_settings(MEDIA_ROOT=Path(tmp) / "media", EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend"):
                with (
                    patch("attendance.services.face_engine.get_face_detector", return_value=fake_detector),
                    patch("attendance.services.face_engine.get_face_recognizer", return_value=fake_recognizer),
                    patch("attendance.services.recognition_service.get_face_detector", return_value=fake_detector),
                    patch("attendance.services.recognition_service.get_face_recognizer", return_value=fake_recognizer),
                ):
                    upload = SimpleUploadedFile("new_person.jpg", img_bytes, content_type="image/jpeg")
                    resp = self.client.post(
                        reverse("register_student"),
                        {"student_id": "2099", "full_name": "Karthik New", "email": "karthik2099@gmail.com", "face_images": [upload]},
                    )
                    self.assertEqual(resp.status_code, 302)
                    new_student = Student.objects.get(student_id="2099")
                    self.assertIsNotNone(new_student.embedding)
                    self.assertEqual(new_student.valid_sample_count, 1)

                    # Frame 1 -> CONFIRMING (1/2)
                    f1 = SimpleUploadedFile("frame1.jpg", img_bytes, content_type="image/jpeg")
                    r1 = self.client.post(reverse("recognize_frame_api"), {"frame": f1})
                    self.assertEqual(r1.status_code, 200)
                    d1 = r1.json()["detections"][0]
                    self.assertEqual(d1["status"], "CONFIRMING")
                    self.assertFalse(d1["attendance_marked"])

                    # Frame 2 -> RECOGNIZED (2/2) -> marks attendance & sends email
                    f2 = SimpleUploadedFile("frame2.jpg", img_bytes, content_type="image/jpeg")
                    r2 = self.client.post(reverse("recognize_frame_api"), {"frame": f2})
                    self.assertEqual(r2.status_code, 200)
                    d2 = r2.json()["detections"][0]
                    self.assertEqual(d2["status"], "RECOGNIZED")
                    self.assertEqual(d2["student_id"], "2099")
                    self.assertTrue(d2["attendance_marked"])
                    self.assertEqual(Attendance.objects.filter(student=new_student).count(), 1)
                    self.assertEqual(len(mail.outbox), 1)

                    # Edit student email
                    edit_resp = self.client.post(
                        reverse("edit_student", args=[new_student.pk]),
                        {"student_id": "2099", "full_name": "Karthik Updated", "email": "karthik.real@gmail.com", "is_active": "on"},
                    )
                    self.assertEqual(edit_resp.status_code, 302)
                    new_student.refresh_from_db()
                    self.assertEqual(new_student.email, "karthik.real@gmail.com")

                    # Verify persistent thumbnail_data renders in student_samples even without media file
                    sample = new_student.face_samples.first()
                    self.assertTrue(sample.thumbnail_data.startswith("data:image/jpeg;base64,"))
                    samples_page = self.client.get(reverse("student_samples", args=[new_student.pk]))
                    self.assertEqual(samples_page.status_code, 200)
                    self.assertContains(samples_page, "data:image/jpeg;base64,")

    def test_sync_embeddings_export_and_import(self):
        from django.core.management import call_command

        st = Student.objects.create(
            student_id="2050",
            full_name="Sync Student",
            email="sync2050@gmail.com",
            embedding=([1.0] + [0.0] * 127),
            valid_sample_count=1,
        )
        FaceSample.objects.create(
            student=st,
            source_filename="s1.jpg",
            file_hash="abc123",
            embedding=([1.0] + [0.0] * 127),
            thumbnail_data="data:image/jpeg;base64,/9j/4AAQ",
            blur_score=80.0,
            brightness=120.0,
            face_width=100,
            face_height=100,
        )
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp) / "bundle.json"
            call_command("sync_embeddings", export=True, file=str(bundle))
            self.assertTrue(bundle.exists())

            Student.objects.filter(student_id="2050").delete()
            self.assertFalse(Student.objects.filter(student_id="2050").exists())

            call_command("sync_embeddings", "--import", "--file", str(bundle))
            restored = Student.objects.get(student_id="2050")
            self.assertIsNotNone(restored.embedding)
            self.assertEqual(restored.valid_sample_count, 1)
            self.assertEqual(restored.face_samples.first().thumbnail_data, "data:image/jpeg;base64,/9j/4AAQ")

    def test_ensure_superuser_creates_and_updates_password(self):
        import os
        from django.core.management import call_command

        User = get_user_model()
        with patch.dict(
            os.environ,
            {
                "DJANGO_SUPERUSER_USERNAME": "renderadmin",
                "DJANGO_SUPERUSER_EMAIL": "render@example.com",
                "DJANGO_SUPERUSER_PASSWORD": "InitialPassword123!",
            },
            clear=False,
        ):
            call_command("ensure_superuser", verbosity=0)
            user = User.objects.get(username="renderadmin")
            self.assertTrue(user.check_password("InitialPassword123!"))
            self.assertTrue(user.is_superuser)

        with patch.dict(
            os.environ,
            {
                "DJANGO_SUPERUSER_USERNAME": "renderadmin",
                "DJANGO_SUPERUSER_EMAIL": "render2@example.com",
                "DJANGO_SUPERUSER_PASSWORD": "UpdatedPassword456!",
            },
            clear=False,
        ):
            call_command("ensure_superuser", verbosity=0)
            user.refresh_from_db()
            self.assertTrue(user.check_password("UpdatedPassword456!"))
            self.assertEqual(user.email, "render2@example.com")



