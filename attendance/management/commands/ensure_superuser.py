from django.core.management.base import BaseCommand
from attendance.services.admin_account_service import sync_configured_admin_account


class Command(BaseCommand):
    help = "Create or update initial superuser from DJANGO_SUPERUSER_* environment variables."

    def handle(self, *args, **options):
        status, username = sync_configured_admin_account(use_static_fallback=False)
        if status == "skipped":
            self.stdout.write("Skipping ensure_superuser: DJANGO_SUPERUSER_PASSWORD not set.")
        elif status == "created":
            self.stdout.write(self.style.SUCCESS(f"Created superuser '{username}'."))
        elif status == "updated":
            self.stdout.write(self.style.SUCCESS(f"Updated superuser '{username}'."))
        else:
            self.stdout.write(f"Superuser '{username}' already up to date.")
