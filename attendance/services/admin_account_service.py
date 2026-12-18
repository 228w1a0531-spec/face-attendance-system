import logging
import os
from django.contrib.auth import get_user_model

logger = logging.getLogger("attendance")


def sync_configured_admin_account() -> tuple[str, str]:
    """
    Create or update the fixed superuser account from DJANGO_SUPERUSER_* env vars.
    Returns (status, username) where status is 'skipped', 'created', 'updated', or 'unchanged'.
    """
    username = (os.getenv("DJANGO_SUPERUSER_USERNAME") or "admin").strip()
    email = (os.getenv("DJANGO_SUPERUSER_EMAIL") or "admin@example.com").strip()
    password = os.getenv("DJANGO_SUPERUSER_PASSWORD", "").strip()

    if not username or not password:
        return "skipped", username

    User = get_user_model()
    existing = User.objects.filter(username__iexact=username).first()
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
            logger.info("Synced fixed Admin account '%s' from environment config.", existing.username)
            return "updated", existing.username
        return "unchanged", existing.username

    User.objects.create_superuser(username=username, email=email, password=password)
    logger.info("Created fixed Admin account '%s' from environment config.", username)
    return "created", username
