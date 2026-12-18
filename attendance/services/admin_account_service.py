import logging
import os
from django.conf import settings
from django.contrib.auth import get_user_model

logger = logging.getLogger("attendance")


def _upsert_role_account(
    *,
    username: str,
    email: str,
    password: str,
    is_admin: bool,
    first_name: str = "",
) -> tuple[str, str]:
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
        if first_name and existing.first_name != first_name:
            existing.first_name = first_name
            changed = True
        expected_flags = {
            "is_active": True,
            "is_staff": is_admin,
            "is_superuser": is_admin,
        }
        for flag, target_val in expected_flags.items():
            if getattr(existing, flag) != target_val:
                setattr(existing, flag, target_val)
                changed = True
        if changed:
            existing.save()
            logger.info("Synced static %s account '%s'.", "Admin" if is_admin else "Teacher", existing.username)
            return "updated", existing.username
        return "unchanged", existing.username

    if is_admin:
        User.objects.create_superuser(
            username=username,
            email=email,
            password=password,
            first_name=first_name,
        )
    else:
        User.objects.create_user(
            username=username,
            email=email,
            password=password,
            first_name=first_name,
            is_staff=False,
            is_superuser=False,
        )
    logger.info("Created static %s account '%s'.", "Admin" if is_admin else "Teacher", username)
    return "created", username


def sync_static_admin_account() -> tuple[str, str]:
    """Create or update the fixed static Admin account (admin / Admin@123)."""
    username = getattr(settings, "STATIC_ADMIN_USERNAME", "admin")
    password = getattr(settings, "STATIC_ADMIN_PASSWORD", "Admin@123")
    return _upsert_role_account(
        username=username,
        email="admin@schoolbus.local",
        password=password,
        is_admin=True,
        first_name="Transport Admin",
    )


def sync_configured_admin_account(*, use_static_fallback: bool = True) -> tuple[str, str]:
    """
    Create or update the fixed Admin account from DJANGO_SUPERUSER_* env vars
    or static default credentials (admin / Admin@123).
    """
    env_pass = os.getenv("DJANGO_SUPERUSER_PASSWORD", "").strip()
    username = (
        os.getenv("DJANGO_SUPERUSER_USERNAME", "").strip()
        or getattr(settings, "STATIC_ADMIN_USERNAME", "admin")
    )
    email = os.getenv("DJANGO_SUPERUSER_EMAIL", "").strip() or "admin@schoolbus.local"
    password = env_pass or (getattr(settings, "STATIC_ADMIN_PASSWORD", "Admin@123") if use_static_fallback else "")
    return _upsert_role_account(
        username=username,
        email=email,
        password=password,
        is_admin=True,
        first_name="Transport Admin",
    )


def sync_static_teacher_account() -> tuple[str, str]:
    """Create or update the static Teacher / User account (teacher / Teacher@123)."""
    username = getattr(settings, "STATIC_TEACHER_USERNAME", "teacher")
    password = getattr(settings, "STATIC_TEACHER_PASSWORD", "Teacher@123")
    return _upsert_role_account(
        username=username,
        email="teacher@schoolbus.local",
        password=password,
        is_admin=False,
        first_name="School Teacher",
    )
