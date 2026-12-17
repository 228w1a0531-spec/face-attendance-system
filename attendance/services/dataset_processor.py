import csv
from dataclasses import dataclass
import hashlib
import logging
from pathlib import Path
import re
import time
import cv2
import numpy as np
from django.conf import settings
from django.core.files.base import ContentFile
from django.db import transaction
from django.utils import timezone
from attendance.models import (
    DatasetImageResult,
    DatasetProcessingRun,
    FaceSample,
    Student,
    SystemSettings,
)
from attendance.services.embedding_service import rebuild_student_embedding
from attendance.services.face_detection import (
    FaceValidationError,
    QualityThresholds,
    get_face_detector,
    make_thumbnail_data_url,
    verify_detector_model,
)
from attendance.services.face_recognition import (
    get_face_recognizer,
    verify_recognizer_model,
)
from attendance.student_mapping import STUDENT_DATASET_MAPPING, resolve_student_mapping

logger = logging.getLogger("attendance")


def _natural_sort_key(text: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]


def compute_file_sha256(file_path: Path, chunk_size: int = 65536) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_image_safely(file_path: Path) -> np.ndarray | None:
    """Read an image file one-by-one without holding dataset-wide buffers in RAM."""
    try:
        raw = np.fromfile(str(file_path), dtype=np.uint8)
        if raw.size == 0:
            return None
        return cv2.imdecode(raw, cv2.IMREAD_COLOR)
    except Exception as exc:
        logger.warning("Failed reading image %s: %s", file_path, exc)
        return None


def import_mapped_students() -> dict:
    """Idempotently register or update all 14 mapped students without creating duplicates."""
    created_count = 0
    updated_count = 0
    for entry in STUDENT_DATASET_MAPPING:
        existing = Student.objects.filter(student_id=entry.student_id).first()
        if existing is None:
            existing = Student.objects.filter(email=entry.email).first()

        if existing is None:
            Student.objects.create(
                student_id=entry.student_id,
                full_name=entry.student_name,
                email=entry.email,
                folder_name=entry.folder_name,
                is_active=True,
            )
            created_count += 1
        else:
            changed = False
            if existing.student_id != entry.student_id:
                existing.student_id = entry.student_id
                changed = True
            if existing.full_name != entry.student_name:
                existing.full_name = entry.student_name
                changed = True
            if existing.email != entry.email:
                existing.email = entry.email
                changed = True
            if existing.folder_name != entry.folder_name:
                existing.folder_name = entry.folder_name
                changed = True
            if changed:
                existing.save()
                updated_count += 1
    return {
        "created": created_count,
        "updated": updated_count,
        "total_mapped": len(STUDENT_DATASET_MAPPING),
    }


@dataclass
class DiscoveredFolder:
    folder_path: Path
    folder_name: str
    student: Student | None
    image_paths: list[Path]


class DatasetProcessor:
    """One-by-one, idempotent, resumable dataset processor for YuNet + SFace enrollment."""

    def __init__(self, dataset_dir: Path | str | None = None):
        cfg = SystemSettings.get_solo()
        self.dataset_dir = Path(dataset_dir or cfg.dataset_dir or settings.DATASET_DIR)
        self.supported_extensions = tuple(ext.lower() for ext in settings.SUPPORTED_IMAGE_EXTENSIONS)

    def verify_models_ready(self) -> None:
        verify_detector_model()
        verify_recognizer_model()
        get_face_detector()
        get_face_recognizer()

    def scan_folders(self) -> list[DiscoveredFolder]:
        if not self.dataset_dir.exists() or not self.dataset_dir.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {self.dataset_dir}")

        import_mapped_students()

        folders = sorted(
            [p for p in self.dataset_dir.iterdir() if p.is_dir()],
            key=lambda p: _natural_sort_key(p.name),
        )
        discovered: list[DiscoveredFolder] = []
        for folder in folders:
            entry = resolve_student_mapping(folder.name)
            student = None
            if entry is not None:
                student = Student.objects.filter(student_id=entry.student_id).first()

            image_paths = sorted(
                [
                    item
                    for item in folder.iterdir()
                    if item.is_file() and item.suffix.lower() in self.supported_extensions
                ],
                key=lambda p: _natural_sort_key(p.name),
            )
            discovered.append(
                DiscoveredFolder(
                    folder_path=folder,
                    folder_name=folder.name,
                    student=student,
                    image_paths=image_paths,
                )
            )
        return discovered

    def _get_or_start_run(self, resume: bool) -> tuple[DatasetProcessingRun, bool]:
        resolved_path = str(self.dataset_dir.resolve())
        if resume:
            existing = (
                DatasetProcessingRun.objects.filter(
                    dataset_path=resolved_path,
                    status__in=["INTERRUPTED", "RUNNING"],
                )
                .order_by("-started_at")
                .first()
            )
            if existing is not None:
                existing.status = "RUNNING"
                existing.save(update_fields=["status"])
                return existing, True

        run = DatasetProcessingRun.objects.create(
            dataset_path=resolved_path,
            status="RUNNING",
        )
        return run, False

    def _write_csv_report(self, run: DatasetProcessingRun, output_path: Path | None = None) -> Path:
        reports_dir = Path(settings.REPORTS_ROOT)
        reports_dir.mkdir(parents=True, exist_ok=True)
        csv_path = Path(output_path) if output_path else reports_dir / f"dataset_report_run_{run.pk}.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)

        results = run.image_results.select_related("student").order_by("folder_name", "filename")
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["SECTION", "KEY", "VALUE", "EXTRA_1", "EXTRA_2", "EXTRA_3", "EXTRA_4"])
            writer.writerow(["SUMMARY", "Run ID", run.pk, "", "", "", ""])
            writer.writerow(["SUMMARY", "Dataset Path", run.dataset_path, "", "", "", ""])
            writer.writerow(["SUMMARY", "Status", run.status, "", "", "", ""])
            writer.writerow(["SUMMARY", "Total Student Folders", run.total_folders, "", "", "", ""])
            writer.writerow(["SUMMARY", "Total Images Discovered", run.total_images_discovered, "", "", "", ""])
            writer.writerow(["SUMMARY", "Total Valid Images", run.total_valid_images, "", "", "", ""])
            writer.writerow(["SUMMARY", "Total Rejected Images", run.total_rejected_images, "", "", "", ""])
            writer.writerow(["SUMMARY", "Total Faces Detected", run.total_faces_detected, "", "", "", ""])
            writer.writerow(["SUMMARY", "Total Student Embeddings Generated", run.total_embeddings_generated, "", "", "", ""])
            writer.writerow(["SUMMARY", "Duration Seconds", f"{run.duration_seconds:.2f}", "", "", "", ""])
            writer.writerow([])
            writer.writerow(["STUDENT_SUMMARY", "Folder", "Student ID", "Student Name", "Discovered", "Valid", "Rejected"])
            for folder_name, stats in (run.student_summary or {}).items():
                writer.writerow([
                    "STUDENT_SUMMARY",
                    folder_name,
                    stats.get("student_id", ""),
                    stats.get("student_name", ""),
                    stats.get("discovered", 0),
                    stats.get("valid", 0),
                    stats.get("rejected", 0),
                ])
            writer.writerow([])
            writer.writerow([
                "IMAGE_DETAIL",
                "Folder",
                "Filename",
                "Student ID",
                "Status",
                "Rejection Reason",
                "Faces Detected / Blur / Brightness",
            ])
            for item in results:
                metrics = (
                    f"faces={item.faces_detected}"
                    + (f", blur={item.blur_score:.1f}" if item.blur_score is not None else "")
                    + (f", brightness={item.brightness:.1f}" if item.brightness is not None else "")
                )
                writer.writerow([
                    "IMAGE_DETAIL",
                    item.folder_name,
                    item.filename,
                    item.student.student_id if item.student else "",
                    item.status,
                    item.rejection_reason,
                    metrics,
                ])
        return csv_path

    def process(
        self,
        *,
        resume: bool = True,
        force: bool = False,
        csv_out: Path | str | None = None,
    ) -> DatasetProcessingRun:
        started_monotonic = time.monotonic()
        self.verify_models_ready()

        detector = get_face_detector()
        recognizer = get_face_recognizer()
        thresholds = QualityThresholds.from_system_settings()
        discovered_folders = self.scan_folders()

        run, resumed = self._get_or_start_run(resume=resume)
        already_processed_paths = set(
            DatasetImageResult.objects.filter(run=run).values_list("file_path", flat=True)
        )

        if force and not resumed:
            logger.info("Force mode enabled: rebuilding student samples from dataset.")

        try:
            for folder_info in discovered_folders:
                student = folder_info.student
                if student is None:
                    logger.warning("Skipping unmapped folder '%s'", folder_info.folder_name)
                    continue

                if force and not resumed:
                    FaceSample.objects.filter(student=student).delete()

                for image_path in folder_info.image_paths:
                    resolved_file = str(image_path.resolve())
                    if resolved_file in already_processed_paths:
                        continue

                    file_hash = compute_file_sha256(image_path)

                    # Idempotent reuse if this exact file was already processed for this student
                    existing_sample = (
                        None
                        if force
                        else FaceSample.objects.filter(student=student, file_hash=file_hash)
                        .exclude(embedding__isnull=True)
                        .first()
                    )

                    if existing_sample is not None:
                        DatasetImageResult.objects.create(
                            run=run,
                            student=student,
                            folder_name=folder_info.folder_name,
                            filename=image_path.name,
                            file_path=resolved_file,
                            file_hash=file_hash,
                            status="VALID",
                            faces_detected=1,
                            blur_score=existing_sample.blur_score,
                            brightness=existing_sample.brightness,
                            face_width=existing_sample.face_width,
                            face_height=existing_sample.face_height,
                        )
                        continue

                    image = read_image_safely(image_path)
                    if image is None:
                        DatasetImageResult.objects.create(
                            run=run,
                            student=student,
                            folder_name=folder_info.folder_name,
                            filename=image_path.name,
                            file_path=resolved_file,
                            file_hash=file_hash,
                            status="REJECTED",
                            rejection_reason="Image could not be decoded (corrupted or unsupported content).",
                            faces_detected=0,
                        )
                        continue

                    try:
                        face_row, quality = detector.validate_single_face(image, thresholds=thresholds)
                        embedding_vec = recognizer.extract_embedding(image, face_row)

                        with transaction.atomic():
                            sample = FaceSample(
                                student=student,
                                thumbnail_data=make_thumbnail_data_url(image),
                                source_path=resolved_file,
                                source_filename=image_path.name,
                                file_hash=file_hash,
                                embedding=embedding_vec.tolist(),
                                detection_confidence=quality["detection_confidence"],
                                blur_score=quality["blur_score"],
                                brightness=quality["brightness"],
                                face_width=quality["face_width"],
                                face_height=quality["face_height"],
                            )
                            try:
                                raw_bytes = image_path.read_bytes()
                                sample.image.save(
                                    f"{student.student_id}_{image_path.name}",
                                    ContentFile(raw_bytes),
                                    save=False,
                                )
                            except OSError:
                                pass
                            sample.save()

                            DatasetImageResult.objects.create(
                                run=run,
                                student=student,
                                folder_name=folder_info.folder_name,
                                filename=image_path.name,
                                file_path=resolved_file,
                                file_hash=file_hash,
                                status="VALID",
                                faces_detected=1,
                                blur_score=quality["blur_score"],
                                brightness=quality["brightness"],
                                face_width=quality["face_width"],
                                face_height=quality["face_height"],
                            )
                    except FaceValidationError as exc:
                        DatasetImageResult.objects.create(
                            run=run,
                            student=student,
                            folder_name=folder_info.folder_name,
                            filename=image_path.name,
                            file_path=resolved_file,
                            file_hash=file_hash,
                            status="REJECTED",
                            rejection_reason=str(exc),
                            faces_detected=exc.faces_detected,
                            blur_score=exc.blur_score,
                            brightness=exc.brightness,
                            face_width=exc.face_width,
                            face_height=exc.face_height,
                        )
                    except Exception as exc:
                        logger.exception("Unexpected error processing %s", image_path)
                        DatasetImageResult.objects.create(
                            run=run,
                            student=student,
                            folder_name=folder_info.folder_name,
                            filename=image_path.name,
                            file_path=resolved_file,
                            file_hash=file_hash,
                            status="REJECTED",
                            rejection_reason=f"Processing error: {exc}",
                            faces_detected=0,
                        )
                    finally:
                        del image

                rebuild_student_embedding(student)

            # Finalize summary counts from persisted DatasetImageResult rows (accurate across resumes)
            all_results = list(run.image_results.select_related("student"))
            student_summary: dict[str, dict] = {}
            for folder_info in discovered_folders:
                if folder_info.student is None:
                    continue
                student_summary[folder_info.folder_name] = {
                    "student_id": folder_info.student.student_id,
                    "student_name": folder_info.student.full_name,
                    "email": folder_info.student.email,
                    "is_placeholder_email": folder_info.student.is_placeholder_email,
                    "discovered": len(folder_info.image_paths),
                    "valid": 0,
                    "rejected": 0,
                    "has_embedding": False,
                }

            total_faces = 0
            valid_total = 0
            rejected_total = 0
            for res in all_results:
                total_faces += res.faces_detected
                bucket = student_summary.setdefault(
                    res.folder_name,
                    {
                        "student_id": res.student.student_id if res.student else "",
                        "student_name": res.student.full_name if res.student else "",
                        "email": res.student.email if res.student else "",
                        "is_placeholder_email": res.student.is_placeholder_email if res.student else False,
                        "discovered": 0,
                        "valid": 0,
                        "rejected": 0,
                        "has_embedding": False,
                    },
                )
                if res.status == "VALID":
                    valid_total += 1
                    bucket["valid"] += 1
                else:
                    rejected_total += 1
                    bucket["rejected"] += 1

            enrolled_students = 0
            for folder_info in discovered_folders:
                if folder_info.student is None:
                    continue
                folder_info.student.refresh_from_db()
                has_emb = bool(folder_info.student.embedding)
                if has_emb:
                    enrolled_students += 1
                if folder_info.folder_name in student_summary:
                    student_summary[folder_info.folder_name]["has_embedding"] = has_emb

            run.total_folders = sum(1 for f in discovered_folders if f.student is not None)
            run.total_images_discovered = len(all_results)
            run.total_valid_images = valid_total
            run.total_rejected_images = rejected_total
            run.total_faces_detected = total_faces
            run.total_embeddings_generated = enrolled_students
            run.duration_seconds = round(run.duration_seconds + (time.monotonic() - started_monotonic), 2)
            run.student_summary = student_summary
            run.status = "COMPLETED"
            run.completed_at = timezone.now()
            csv_path = self._write_csv_report(run, output_path=Path(csv_out) if csv_out else None)
            run.report_csv_path = str(csv_path)
            run.save()
            return run

        except KeyboardInterrupt:
            run.status = "INTERRUPTED"
            run.duration_seconds = round(run.duration_seconds + (time.monotonic() - started_monotonic), 2)
            run.notes = "Interrupted by user; rerun with resume=True to continue."
            run.save(update_fields=["status", "duration_seconds", "notes"])
            raise
        except Exception as exc:
            run.status = "FAILED"
            run.duration_seconds = round(run.duration_seconds + (time.monotonic() - started_monotonic), 2)
            run.notes = str(exc)
            run.save(update_fields=["status", "duration_seconds", "notes"])
            logger.exception("Dataset processing failed")
            raise
