import json
from pathlib import Path
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from django.db import transaction
from attendance.models import FaceSample, Student, SystemSettings
from attendance.services.embedding_service import rebuild_student_embedding
from attendance.services.recognition_service import get_live_recognition_service


class Command(BaseCommand):
    help = "Export or import enrolled student embeddings (and thumbnails) to sync local enrollment to cloud Postgres."

    def add_arguments(self, parser):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--export", action="store_true", help="Export enrolled students & sample embeddings to JSON.")
        group.add_argument("--import", dest="do_import", action="store_true", help="Import enrolled students & embeddings from JSON.")
        parser.add_argument(
            "--file",
            type=str,
            default=str(Path(settings.REPORTS_ROOT) / "enrolled_embeddings.json"),
            help="Path to JSON bundle file.",
        )

    def handle(self, *args, **options):
        bundle_path = Path(options["file"])
        if options["export"]:
            students_payload = []
            for st in Student.objects.all().order_by("student_id"):
                samples_payload = []
                for smp in st.face_samples.all():
                    if not smp.embedding:
                        continue
                    samples_payload.append({
                        "source_filename": smp.source_filename,
                        "file_hash": smp.file_hash,
                        "embedding": smp.embedding,
                        "thumbnail_data": smp.thumbnail_data,
                        "detection_confidence": smp.detection_confidence,
                        "blur_score": smp.blur_score,
                        "brightness": smp.brightness,
                        "face_width": smp.face_width,
                        "face_height": smp.face_height,
                    })
                students_payload.append({
                    "student_id": st.student_id,
                    "full_name": st.full_name,
                    "email": st.email,
                    "phone_number": st.phone_number,
                    "folder_name": st.folder_name,
                    "is_active": st.is_active,
                    "embedding": st.embedding,
                    "samples": samples_payload,
                })
            cfg = SystemSettings.get_solo()
            payload = {
                "face_match_threshold": cfg.face_match_threshold,
                "calibration_summary": cfg.calibration_summary,
                "students": students_payload,
            }
            bundle_path.parent.mkdir(parents=True, exist_ok=True)
            bundle_path.write_text(json.dumps(payload), encoding="utf-8")
            self.stdout.write(
                self.style.SUCCESS(
                    f"Exported {len(students_payload)} student(s) to {bundle_path}."
                )
            )
            return

        if not bundle_path.exists():
            raise CommandError(f"Embedding bundle not found: {bundle_path}")
        data = json.loads(bundle_path.read_text(encoding="utf-8"))
        imported_students = 0
        imported_samples = 0

        with transaction.atomic():
            for item in data.get("students", []):
                student, _ = Student.objects.update_or_create(
                    student_id=item["student_id"],
                    defaults={
                        "full_name": item["full_name"],
                        "email": item["email"],
                        "phone_number": item.get("phone_number", ""),
                        "folder_name": item.get("folder_name", ""),
                        "is_active": item.get("is_active", True),
                    },
                )
                for smp in item.get("samples", []):
                    fhash = smp.get("file_hash", "")
                    if fhash and FaceSample.objects.filter(student=student, file_hash=fhash).exists():
                        continue
                    FaceSample.objects.create(
                        student=student,
                        source_filename=smp.get("source_filename", ""),
                        file_hash=fhash,
                        embedding=smp["embedding"],
                        thumbnail_data=smp.get("thumbnail_data", ""),
                        detection_confidence=smp.get("detection_confidence", 0.0),
                        blur_score=smp.get("blur_score", 50.0),
                        brightness=smp.get("brightness", 120.0),
                        face_width=smp.get("face_width", 100),
                        face_height=smp.get("face_height", 100),
                    )
                    imported_samples += 1

                if student.face_samples.exists():
                    rebuild_student_embedding(student)
                elif item.get("embedding"):
                    student.embedding = item["embedding"]
                    student.save(update_fields=["embedding", "updated_at"])
                imported_students += 1

            if "face_match_threshold" in data:
                cfg = SystemSettings.get_solo()
                cfg.face_match_threshold = float(data["face_match_threshold"])
                if data.get("calibration_summary"):
                    cfg.calibration_summary = data["calibration_summary"]
                cfg.save(update_fields=["face_match_threshold", "calibration_summary", "updated_at"])

        get_live_recognition_service().invalidate_cache()
        self.stdout.write(
            self.style.SUCCESS(
                f"Imported {imported_students} student(s) and {imported_samples} sample(s) from {bundle_path}."
            )
        )
