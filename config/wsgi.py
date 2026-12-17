import os
from django.core.wsgi import get_wsgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "config.settings")
application = get_wsgi_application()

# On ephemeral serverless runtimes (when DATABASE_URL is not configured yet),
# ensure SQLite tables, admin user, and student mapping exist on cold start.
if os.getenv("VERCEL") or os.getenv("VERCEL_ENV"):
    try:
        from django.conf import settings
        from django.core.management import call_command
        from django.db import connection

        if getattr(settings, "DB_IS_EPHEMERAL", False):
            existing_tables = connection.introspection.table_names()
            if "attendance_student" not in existing_tables:
                call_command("migrate", interactive=False, verbosity=0)
                call_command("ensure_superuser", verbosity=0)
                call_command("import_student_dataset", verbosity=0)
    except Exception:
        pass

app = application
