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
    BusTripEvent,
    DatasetImageResult,
    DatasetProcessingRun,
    EmailLog,
    FaceSample,
    SmsLog,
    Student,
    SystemSettings,
    UnknownDetectionLog,
)
from attendance.services.attendance_service import mark_attendance, record_bus_attendance
from attendance.services.dataset_processor import DatasetProcessor, import_mapped_students
from attendance.services.embedding_service import (
    aggregate_embeddings,
    calibrate_similarity_threshold,
    rebuild_student_embedding,
)
from attendance.services.email_service import (
    is_smtp_configured,
    retry_email_log,
    send_absent_email_notification,
    send_test_email,
)
from attendance.services.sms_service import (
    normalize_phone_number,
    send_absent_sms_notification,
    send_attendance_sms_notification,
)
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
        self.user = User.objects.create_superuser(username="admin", email="admin@school.edu", password="StrongPassword123!")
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


class AbsentNotificationAndSmsTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.admin = User.objects.create_user(username="notifyadmin", password="secret")
        self.client.force_login(self.admin)

        self.present_student = Student.objects.create(
            student_id="2101",
            full_name="Present Student",
            email="present2101@gmail.com",
            phone_number="+919876543210",
            is_active=True,
        )
        self.absent_student = Student.objects.create(
            student_id="2102",
            full_name="Absent Student",
            email="absent2102@gmail.com",
            phone_number="+919123456789",
            is_active=True,
        )
        self.placeholder_student = Student.objects.create(
            student_id="2103",
            full_name="Placeholder Student",
            email="placeholder2103@example.com",
            phone_number="",
            is_active=True,
        )
        self.today = timezone.localdate()
        self.attendance = Attendance.objects.create(
            student=self.present_student,
            date=self.today,
            confidence=0.81,
            status="PRESENT",
            email_sent=False,
        )

    def test_phone_number_normalization(self):
        self.assertEqual(normalize_phone_number("9876543210"), "+919876543210")
        self.assertEqual(normalize_phone_number("+91 98765-43210"), "+919876543210")
        self.assertEqual(normalize_phone_number(""), "")
        with self.assertRaises(ValueError):
            normalize_phone_number("123")

    @override_settings(
        EMAIL_BACKEND="django.core.mail.backends.smtp.EmailBackend",
        EMAIL_HOST_USER="yourgmail@gmail.com",
        EMAIL_HOST_PASSWORD="your-16-character-app-password",
    )
    def test_smtp_placeholder_guard_rejects_unconfigured_and_example_email(self):
        self.assertFalse(is_smtp_configured())
        log = send_absent_email_notification(self.absent_student, target_date=self.today)
        self.assertEqual(log.status, "FAILED")
        self.assertIn("not configured", log.error_message)

        with override_settings(
            EMAIL_HOST_USER="real.sender@gmail.com",
            EMAIL_HOST_PASSWORD="abcdefghijklmnop",
        ):
            self.assertTrue(is_smtp_configured())
            ex_log = send_absent_email_notification(self.placeholder_student, target_date=self.today)
            self.assertEqual(ex_log.status, "FAILED")
            self.assertIn("@example.com", ex_log.error_message)

    def test_absent_students_view_and_notifications(self):
        resp = self.client.get(reverse("absent_students"), {"date": self.today.isoformat()})
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "Absent Student")
        self.assertNotContains(resp, "Present Student")

        mail.outbox.clear()
        single_resp = self.client.post(
            reverse("notify_absent_student", args=[self.absent_student.pk]),
            {"date": self.today.isoformat(), "channel": "both"},
        )
        self.assertEqual(single_resp.status_code, 302)
        self.assertEqual(len(mail.outbox), 1)
        self.assertIn("Marked Absent", mail.outbox[0].subject)
        self.assertEqual(EmailLog.objects.filter(student=self.absent_student, notification_type="ABSENT", status="SENT").count(), 1)
        self.assertEqual(SmsLog.objects.filter(student=self.absent_student, notification_type="ABSENT", status="SIMULATED").count(), 1)

        mail.outbox.clear()
        bulk_resp = self.client.post(
            reverse("notify_all_absent"),
            {"date": self.today.isoformat(), "channel": "email"},
        )
        self.assertEqual(bulk_resp.status_code, 302)
        # absent_student + placeholder_student (locmem backend allows sending in tests)
        self.assertEqual(len(mail.outbox), 2)

    def test_present_attendance_resend_and_test_email(self):
        mail.outbox.clear()
        resend_resp = self.client.post(
            reverse("notify_present_attendance", args=[self.attendance.pk]),
            {"channel": "email"},
        )
        self.assertEqual(resend_resp.status_code, 302)
        self.attendance.refresh_from_db()
        self.assertTrue(self.attendance.email_sent)
        self.assertEqual(len(mail.outbox), 1)

        ok, _msg = send_test_email("verify@gmail.com")
        self.assertTrue(ok)
        self.assertEqual(len(mail.outbox), 2)

    @override_settings(
        SMS_PROVIDER="twilio",
        TWILIO_ACCOUNT_SID="AC123",
        TWILIO_AUTH_TOKEN="tok123",
        TWILIO_FROM_NUMBER="+15005550006",
        SMS_AUTO_SEND_ON_PRESENT=True,
    )
    def test_twilio_sms_delivery_mocked_on_present_attendance(self):
        mock_resp = MagicMock()
        mock_resp.read.return_value = b'{"sid": "SM999"}'
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False

        with patch("attendance.services.sms_service.urllib.request.urlopen", return_value=mock_resp) as mock_url:
            att, created = mark_attendance(
                student=self.absent_student,
                confidence=0.88,
            )
            self.assertTrue(created)
            att.refresh_from_db()
            self.assertTrue(att.sms_sent)
            self.assertEqual(mock_url.call_count, 1)
            sms_log = SmsLog.objects.filter(attendance=att, notification_type="PRESENT").first()
            self.assertIsNotNone(sms_log)
            self.assertEqual(sms_log.status, "SENT")
            self.assertEqual(sms_log.provider_message_id, "SM999")

    @override_settings(SMS_PROVIDER="fast2sms", FAST2SMS_API_KEY="f2s_key")
    def test_fast2sms_absent_sms_mocked(self):
        mock_resp = MagicMock()
        mock_resp.read.return_value = b'{"return": true, "request_id": "REQ42"}'
        mock_resp.__enter__.return_value = mock_resp
        mock_resp.__exit__.return_value = False

        with patch("attendance.services.sms_service.urllib.request.urlopen", return_value=mock_resp):
            sms_log = send_absent_sms_notification(self.absent_student, target_date=self.today)
            self.assertEqual(sms_log.status, "SENT")
            self.assertEqual(sms_log.provider, "fast2sms")
            self.assertEqual(sms_log.provider_message_id, "REQ42")

        sms_logs_page = self.client.get(reverse("sms_logs"))
        self.assertEqual(sms_logs_page.status_code, 200)
        self.assertContains(sms_logs_page, "Absent Student")


class SchoolBusLoginLogoutAndRolePermissionsTests(TestCase):
    def setUp(self):
        cfg = SystemSettings.get_solo()
        cfg.bus_scan_gap_seconds = 120
        cfg.temporal_consistency_frames = 1
        cfg.face_match_threshold = 0.50
        cfg.save()
        self.student = Student.objects.create(
            student_id="2201",
            full_name="Bus Student",
            email="bus2201@gmail.com",
            phone_number="+919888777666",
            embedding=([1.0] + [0.0] * 127),
            valid_sample_count=1,
            is_active=True,
        )

    def test_bus_login_logout_and_two_minute_gap(self):
        from datetime import timedelta

        t0 = timezone.now() - timedelta(minutes=10)
        with override_settings(EMAIL_BACKEND="django.core.mail.backends.locmem.EmailBackend"):
            # 1) First scan -> LOGIN (boarded bus)
            o1 = record_bus_attendance(self.student, confidence=0.85, now=t0)
            self.assertEqual(o1.bus_event, "LOGIN")
            self.assertEqual(o1.current_bus_status, "LOGIN")
            self.assertTrue(o1.created)
            self.assertEqual(o1.trip_count, 1)

            # 2) Scan after 30s -> COOLDOWN (< 120s gap)
            o2 = record_bus_attendance(self.student, confidence=0.86, now=t0 + timedelta(seconds=30))
            self.assertEqual(o2.bus_event, "COOLDOWN")
            self.assertEqual(o2.current_bus_status, "LOGIN")
            self.assertFalse(o2.created)
            self.assertEqual(o2.wait_seconds, 90)
            self.assertEqual(BusTripEvent.objects.filter(student=self.student).count(), 1)

            # 3) Scan after 130s -> LOGOUT (exited bus)
            o3 = record_bus_attendance(self.student, confidence=0.87, now=t0 + timedelta(seconds=130))
            self.assertEqual(o3.bus_event, "LOGOUT")
            self.assertEqual(o3.current_bus_status, "LOGOUT")
            self.assertTrue(o3.created)
            self.assertTrue(EmailLog.objects.filter(student=self.student, notification_type="BUS_LOGOUT", status="SENT").exists())

            # 4) Re-scan only 50s after LOGOUT -> COOLDOWN (< 2-min gap before re-login)
            o4 = record_bus_attendance(self.student, confidence=0.88, now=t0 + timedelta(seconds=180))
            self.assertEqual(o4.bus_event, "COOLDOWN")
            self.assertEqual(o4.current_bus_status, "LOGOUT")
            self.assertFalse(o4.created)
            self.assertEqual(o4.wait_seconds, 70)

            # 5) Re-scan 130s after LOGOUT -> LOGIN (trip 2)
            o5 = record_bus_attendance(self.student, confidence=0.89, now=t0 + timedelta(seconds=260))
            self.assertEqual(o5.bus_event, "LOGIN")
            self.assertEqual(o5.current_bus_status, "LOGIN")
            self.assertTrue(o5.created)
            self.assertEqual(o5.trip_count, 2)
            self.assertEqual(BusTripEvent.objects.filter(student=self.student).count(), 3)
            self.assertTrue(EmailLog.objects.filter(student=self.student, notification_type="BUS_LOGIN", status="SENT").exists())

    def test_separate_teacher_and_admin_registration_login_and_permissions(self):
        User = get_user_model()
        # Bootstrap admin exists
        existing_admin = User.objects.create_superuser("chiefadmin", "chief@school.edu", "StrongAdminPass123!")

        # 1) Register a Teacher / User via /user-register/
        reg_resp = self.client.post(
            reverse("user_register"),
            {
                "username": "teacher_sita",
                "first_name": "Sita Devi",
                "email": "sita@school.edu",
                "password": "TeacherStrongPass123!",
                "confirm_password": "TeacherStrongPass123!",
            },
        )
        self.assertEqual(reg_resp.status_code, 302)
        teacher = User.objects.get(username="teacher_sita")
        self.assertFalse(teacher.is_staff)
        self.assertFalse(teacher.is_superuser)

        # 2) Teacher cannot log into Admin Login portal
        bad_admin_login = self.client.post(
            reverse("admin_login"),
            {"login_role": "admin", "username": "teacher_sita", "password": "TeacherStrongPass123!"},
        )
        self.assertEqual(bad_admin_login.status_code, 200)
        self.assertContains(bad_admin_login, "Teacher/User account")
        self.assertNotIn("_auth_user_id", self.client.session)

        # 3) Teacher logs into Teacher/User Login portal
        ok_user_login = self.client.post(
            reverse("user_login"),
            {"login_role": "user", "username": "teacher_sita", "password": "TeacherStrongPass123!"},
        )
        self.assertEqual(ok_user_login.status_code, 302)

        # Teacher CAN access dashboard, dataset update, students, camera, bus logs, absent, reports
        for route_name in ("dashboard", "student_list", "dataset_enrollment", "dataset_report", "camera", "attendance_list", "bus_trip_logs", "absent_students", "attendance_reports"):
            resp = self.client.get(reverse(route_name))
            self.assertEqual(resp.status_code, 200, f"Teacher should access {route_name}")

        dash_html = self.client.get(reverse("dashboard")).content.decode("utf-8")
        self.assertIn("AI School Bus Students Monitoring System", dash_html)
        self.assertNotIn(reverse("system_settings"), dash_html)
        self.assertNotIn(reverse("user_management"), dash_html)

        # Teacher CANNOT access Admin-only routes (403 Forbidden)
        for admin_route in ("system_settings", "user_management"):
            self.assertEqual(self.client.get(reverse(admin_route)).status_code, 403)
        self.assertEqual(self.client.post(reverse("delete_student_biometrics", args=[self.student.pk])).status_code, 403)
        self.assertEqual(self.client.post(reverse("delete_student", args=[self.student.pk])).status_code, 403)
        self.assertEqual(self.client.post(reverse("toggle_student_active", args=[self.student.pk])).status_code, 403)

        self.client.logout()

        # 4) Admin registration & Django /admin/ are completely disabled/hidden
        self.assertEqual(self.client.get("/admin/").status_code, 404)
        self.assertEqual(self.client.get("/admin-register/").status_code, 404)

        # Admin cannot log into Teacher/User portal; succeeds in Admin Login and accesses Admin-only routes
        bad_user_login = self.client.post(
            reverse("user_login"),
            {"login_role": "user", "username": "chiefadmin", "password": "StrongAdminPass123!"},
        )
        self.assertEqual(bad_user_login.status_code, 200)
        self.assertContains(bad_user_login, "Admin account")

        ok_admin_login = self.client.post(
            reverse("admin_login"),
            {"login_role": "admin", "username": "chiefadmin", "password": "StrongAdminPass123!"},
        )
        self.assertEqual(ok_admin_login.status_code, 302)
        self.assertEqual(self.client.get(reverse("system_settings")).status_code, 200)
        self.assertEqual(self.client.get(reverse("user_management")).status_code, 200)
        admin_dash_html = self.client.get(reverse("dashboard")).content.decode("utf-8")
        self.assertNotIn('href="/admin/"', admin_dash_html)

    def test_fixed_admin_auto_sync_from_env_on_admin_login(self):
        import os

        with patch.dict(
            os.environ,
            {
                "DJANGO_SUPERUSER_USERNAME": "fixedadmin",
                "DJANGO_SUPERUSER_EMAIL": "fixed@school.edu",
                "DJANGO_SUPERUSER_PASSWORD": "FixedPassword123!",
            },
            clear=False,
        ):
            resp = self.client.post(
                reverse("admin_login"),
                {"login_role": "admin", "username": "FixedAdmin", "password": "FixedPassword123!"},
            )
            self.assertEqual(resp.status_code, 302)
            self.assertEqual(self.client.get(reverse("system_settings")).status_code, 200)

    def test_static_admin_and_teacher_credentials_work_out_of_the_box(self):
        # Static Teacher login works without manual registration or env setup
        t_resp = self.client.post(
            reverse("user_login"),
            {"login_role": "user", "username": "teacher", "password": "Teacher@123"},
        )
        self.assertEqual(t_resp.status_code, 302)
        self.assertEqual(self.client.get(reverse("dataset_enrollment")).status_code, 200)
        self.assertEqual(self.client.get(reverse("system_settings")).status_code, 403)
        self.client.logout()

        # Static Admin login works without manual createsuperuser or env setup
        a_resp = self.client.post(
            reverse("admin_login"),
            {"login_role": "admin", "username": "admin", "password": "Admin@123"},
        )
        self.assertEqual(a_resp.status_code, 302)
        self.assertEqual(self.client.get(reverse("system_settings")).status_code, 200)
        self.assertEqual(self.client.get(reverse("user_management")).status_code, 200)





