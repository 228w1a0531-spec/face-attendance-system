import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
application = get_wsgi_application()

# Ensure runtime DB/superuser/embeddings initialization on cloud platforms:
# - On Vercel (both ephemeral SQLite and fresh Postgres), initialize tables,
#   14 mapped students, and precomputed embeddings if the DB is still empty.
# - Whenever DJANGO_SUPERUSER_PASSWORD is configured, sync the superuser on boot
#   so Render/Vercel env restarts also apply credential updates without a rebuild.
try:
    from django.conf import settings
    from django.core.management import call_command
    from django.db import connection

    if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
        existing_tables = connection.introspection.table_names()
        if "attendance_student" not in existing_tables or "django_session" not in existing_tables:
            call_command("migrate", interactive=False, verbosity=0)
            call_command("import_student_dataset", verbosity=0)

        from attendance.models import FaceSample

        bundle_path = settings.BASE_DIR / "reports" / "enrolled_embeddings.json"
        if bundle_path.exists() and not FaceSample.objects.exists():
            call_command("sync_embeddings", "--import", "--file", str(bundle_path), verbosity=0)

    if os.getenv("DJANGO_SUPERUSER_PASSWORD", "").strip():
        call_command("ensure_superuser", verbosity=0)
except Exception:
    import traceback
    traceback.print_exc()

app = application
