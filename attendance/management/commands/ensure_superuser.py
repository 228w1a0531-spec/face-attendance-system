import os
from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Create or update initial superuser from DJANGO_SUPERUSER_* environment variables."

    def handle(self, *args, **options):
        username = (os.getenv("DJANGO_SUPERUSER_USERNAME") or "admin").strip()
        email = (os.getenv("DJANGO_SUPERUSER_EMAIL") or "admin@example.com").strip()
        password = os.getenv("DJANGO_SUPERUSER_PASSWORD", "").strip()

        if not username or not password:
            self.stdout.write(
                "Skipping ensure_superuser: DJANGO_SUPERUSER_PASSWORD not set."
            )
            return

        User = get_user_model()
        existing = User.objects.filter(username=username).first()
        if existing is not None:
            changed = False
            if not existing.check_password(password):
                existing.set_password(password)
                changed = True
            if email and existing.email != email:
                existing.email = email
                changed = True
            for flag in ("is_active", "is_staff", "is_superuser"):
                if not getattr(existing, flag):
                    setattr(existing, flag, True)
                    changed = True
            if changed:
                existing.save()
                self.stdout.write(self.style.SUCCESS(f"Updated superuser '{username}'."))
            else:
                self.stdout.write(f"Superuser '{username}' already up to date.")
            return

        User.objects.create_superuser(username=username, email=email, password=password)
        self.stdout.write(self.style.SUCCESS(f"Created superuser '{username}'."))
