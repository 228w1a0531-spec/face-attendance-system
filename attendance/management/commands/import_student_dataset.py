from django.core.management.base import BaseCommand
from attendance.services.dataset_processor import import_mapped_students
from attendance.student_mapping import STUDENT_DATASET_MAPPING


class Command(BaseCommand):
    help = "Idempotently import/update the 14 mapped student records in the database."

    def handle(self, *args, **options):
        summary = import_mapped_students()
        self.stdout.write(
            self.style.SUCCESS(
                f"Student mapping sync complete: created={summary['created']}, "
                f"updated={summary['updated']}, total_mapped={summary['total_mapped']}."
            )
        )
        placeholders = [s for s in STUDENT_DATASET_MAPPING if s.is_placeholder_email]
        if placeholders:
            self.stdout.write(
                self.style.WARNING(
                    f"Note: {len(placeholders)} student(s) use fictional @example.com emails. "
                    "Replace them with real addresses before expecting Gmail delivery."
                )
            )
