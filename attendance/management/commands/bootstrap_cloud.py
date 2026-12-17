import os
from django.conf import settings
from django.core.management import call_command
from django.core.management.base import BaseCommand
from attendance.models import FaceSample


class Command(BaseCommand):
    help = "Run migrations, superuser sync, and precomputed embedding import when DATABASE_URL is configured."

    def handle(self, *args, **options):
        if not os.getenv("DATABASE_URL", "").strip():
            self.stdout.write("Skipping bootstrap_cloud: DATABASE_URL is not set.")
            return

        call_command("migrate", interactive=False)
        call_command("ensure_superuser")
        call_command("import_student_dataset")

        bundle_path = settings.BASE_DIR / "reports" / "enrolled_embeddings.json"
        if bundle_path.exists() and not FaceSample.objects.exists():
            call_command("sync_embeddings", "--import", "--file", str(bundle_path))
        self.stdout.write(self.style.SUCCESS("Cloud database bootstrap complete."))
