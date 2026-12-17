import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
application = get_wsgi_application()

# Ensure runtime DB/superuser initialization on cloud platforms:
# - On Vercel ephemeral SQLite, create tables and student mapping on cold start.
# - Whenever DJANGO_SUPERUSER_PASSWORD is configured, sync the superuser on boot
#   so Render env-only restarts also apply credential updates without a rebuild.
try:
    from django.conf import settings
    from django.core.management import call_command
    from django.db import connection

    if (os.getenv("VERCEL") or os.getenv("VERCEL_ENV")) and getattr(settings, "DB_IS_EPHEMERAL", False):
        existing_tables = connection.introspection.table_names()
        if "attendance_student" not in existing_tables:
            call_command("migrate", interactive=False, verbosity=0)
            call_command("import_student_dataset", verbosity=0)

    if os.getenv("DJANGO_SUPERUSER_PASSWORD", "").strip():
        call_command("ensure_superuser", verbosity=0)
except Exception:
    pass

app = application
