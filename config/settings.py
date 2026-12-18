import importlib.util
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

IS_VERCEL = bool(os.getenv("VERCEL") or os.getenv("VERCEL_ENV"))
IS_RENDER = bool(os.getenv("RENDER"))

SECRET_KEY = os.getenv("SECRET_KEY", "dev-only-change-this-key")
DEBUG = os.getenv("DEBUG", "True").lower() == "true"

ALLOWED_HOSTS = [
    x.strip()
    for x in os.getenv("ALLOWED_HOSTS", "127.0.0.1,localhost").split(",")
    if x.strip()
]
for _dynamic_host_var in ("RENDER_EXTERNAL_HOSTNAME", "VERCEL_URL", "VERCEL_PROJECT_PRODUCTION_URL"):
    _host_val = os.getenv(_dynamic_host_var, "").strip()
    if _host_val and _host_val not in ALLOWED_HOSTS:
        ALLOWED_HOSTS.append(_host_val)
if IS_VERCEL and ".vercel.app" not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append(".vercel.app")
if IS_RENDER and ".onrender.com" not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append(".onrender.com")

CSRF_TRUSTED_ORIGINS = [
    x.strip()
    for x in os.getenv("CSRF_TRUSTED_ORIGINS", "").split(",")
    if x.strip()
]
for _origin_host in (
    os.getenv("RENDER_EXTERNAL_HOSTNAME", "").strip(),
    os.getenv("VERCEL_URL", "").strip(),
    os.getenv("VERCEL_PROJECT_PRODUCTION_URL", "").strip(),
):
    if _origin_host:
        _https_origin = f"https://{_origin_host}"
        if _https_origin not in CSRF_TRUSTED_ORIGINS:
            CSRF_TRUSTED_ORIGINS.append(_https_origin)

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "attendance",
]

HAS_WHITENOISE = importlib.util.find_spec("whitenoise") is not None

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
]
if HAS_WHITENOISE:
    MIDDLEWARE.append("whitenoise.middleware.WhiteNoiseMiddleware")
MIDDLEWARE.extend([
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
])

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [BASE_DIR / "templates"],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    }
]

WSGI_APPLICATION = "config.wsgi.application"

DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
if DATABASE_URL and importlib.util.find_spec("dj_database_url") is not None:
    import dj_database_url

    _require_ssl = (
        not DEBUG
        and "localhost" not in DATABASE_URL
        and "127.0.0.1" not in DATABASE_URL
    )
    DATABASES = {
        "default": dj_database_url.parse(
            DATABASE_URL,
            conn_max_age=0 if IS_VERCEL else 600,
            ssl_require=_require_ssl,
        )
    }
    DATABASES["default"]["CONN_HEALTH_CHECKS"] = True
    DB_IS_EPHEMERAL = False
    DB_BACKEND_LABEL = "PostgreSQL (Persistent)"
else:
    _sqlite_path = Path("/tmp/db.sqlite3") if IS_VERCEL else (BASE_DIR / "db.sqlite3")
    DATABASES = {
        "default": {
            "ENGINE": "django.db.backends.sqlite3",
            "NAME": _sqlite_path,
        }
    }
    DB_IS_EPHEMERAL = IS_VERCEL
    DB_BACKEND_LABEL = (
        "SQLite (/tmp Ephemeral - Connect DATABASE_URL)"
        if IS_VERCEL
        else "SQLite (Local Persistent)"
    )

if DB_IS_EPHEMERAL:
    # Keep login sessions stable across serverless invocations when no persistent DB is attached.
    SESSION_ENGINE = "django.contrib.sessions.backends.signed_cookies"
else:
    SESSION_ENGINE = "django.contrib.sessions.backends.db"

AUTH_PASSWORD_VALIDATORS = [
    {"NAME": "django.contrib.auth.password_validation.UserAttributeSimilarityValidator"},
    {"NAME": "django.contrib.auth.password_validation.MinimumLengthValidator"},
    {"NAME": "django.contrib.auth.password_validation.CommonPasswordValidator"},
    {"NAME": "django.contrib.auth.password_validation.NumericPasswordValidator"},
]

LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [BASE_DIR / "static"]
STATIC_ROOT = BASE_DIR / "staticfiles"

if HAS_WHITENOISE:
    STORAGES = {
        "default": {
            "BACKEND": "django.core.files.storage.FileSystemStorage",
        },
        "staticfiles": {
            "BACKEND": "whitenoise.storage.CompressedStaticFilesStorage",
        },
    }

MEDIA_URL = "/media/"
_runtime_tmp = Path("/tmp/face_attendance") if IS_VERCEL else BASE_DIR
MEDIA_ROOT = Path(os.getenv("MEDIA_ROOT", str(_runtime_tmp / "media")))
REPORTS_ROOT = Path(os.getenv("REPORTS_ROOT", str(_runtime_tmp / "reports")))
LOGS_ROOT = Path(os.getenv("LOGS_ROOT", str(_runtime_tmp / "logs")))
MODELS_DIR = Path(os.getenv("MODELS_DIR", str(BASE_DIR / "models")))
DATASET_DIR = Path(os.getenv("DATASET_DIR", str(BASE_DIR / "student dataset")))

for _dir in (MEDIA_ROOT, REPORTS_ROOT, LOGS_ROOT):
    try:
        Path(_dir).mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
try:
    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
except OSError:
    MODELS_DIR = Path("/tmp/face_attendance/models")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

LOGIN_URL = "/login/"
LOGIN_REDIRECT_URL = "/"
LOGOUT_REDIRECT_URL = "/login/"

if not DEBUG:
    SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_BROWSER_XSS_FILTER = True
    SECURE_CONTENT_TYPE_NOSNIFF = True

EMAIL_BACKEND = os.getenv("EMAIL_BACKEND", "django.core.mail.backends.smtp.EmailBackend")
EMAIL_HOST = os.getenv("EMAIL_HOST", "smtp.gmail.com")
EMAIL_PORT = int(os.getenv("EMAIL_PORT", "587"))
EMAIL_USE_TLS = os.getenv("EMAIL_USE_TLS", "True").lower() == "true"
EMAIL_HOST_USER = os.getenv("EMAIL_HOST_USER", "")
EMAIL_HOST_PASSWORD = os.getenv("EMAIL_HOST_PASSWORD", "")
DEFAULT_FROM_EMAIL = os.getenv("DEFAULT_FROM_EMAIL", EMAIL_HOST_USER or "noreply@localhost")
EMAIL_TIMEOUT = int(os.getenv("EMAIL_TIMEOUT", "15"))

# SMS Notification Settings (supported providers: console, twilio, fast2sms)
SMS_PROVIDER = os.getenv("SMS_PROVIDER", "console").strip().lower()
SMS_AUTO_SEND_ON_PRESENT = os.getenv("SMS_AUTO_SEND_ON_PRESENT", "True").lower() == "true"
DEFAULT_COUNTRY_CODE = os.getenv("DEFAULT_COUNTRY_CODE", "+91").strip()
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "").strip()
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "").strip()
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER", "").strip()
FAST2SMS_API_KEY = os.getenv("FAST2SMS_API_KEY", "").strip()

FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.40"))
TEMPORAL_CONSISTENCY_FRAMES = int(os.getenv("TEMPORAL_CONSISTENCY_FRAMES", "3"))
RECOGNITION_COOLDOWN_SECONDS = int(os.getenv("RECOGNITION_COOLDOWN_SECONDS", "5"))
BUS_SCAN_GAP_SECONDS = int(os.getenv("BUS_SCAN_GAP_SECONDS", "120"))
ADMIN_REGISTRATION_CODE = os.getenv("ADMIN_REGISTRATION_CODE", "").strip()
STATIC_ADMIN_USERNAME = os.getenv("STATIC_ADMIN_USERNAME", "admin").strip()
STATIC_ADMIN_PASSWORD = os.getenv("STATIC_ADMIN_PASSWORD", "Admin@123").strip()
STATIC_TEACHER_USERNAME = os.getenv("STATIC_TEACHER_USERNAME", "teacher").strip()
STATIC_TEACHER_PASSWORD = os.getenv("STATIC_TEACHER_PASSWORD", "Teacher@123").strip()
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))

FACE_DETECTOR_MODEL = MODELS_DIR / "face_detection_yunet_2023mar.onnx"
FACE_RECOGNIZER_MODEL = MODELS_DIR / "face_recognition_sface_2021dec.onnx"

MIN_IMAGE_SIDE = int(os.getenv("MIN_IMAGE_SIDE", "160"))
MIN_FACE_SIZE = int(os.getenv("MIN_FACE_SIZE", "60"))
MIN_BLUR_SCORE = float(os.getenv("MIN_BLUR_SCORE", "50.0"))
MIN_BRIGHTNESS = float(os.getenv("MIN_BRIGHTNESS", "30.0"))
MAX_BRIGHTNESS = float(os.getenv("MAX_BRIGHTNESS", "230.0"))
MIN_VALID_SAMPLES_PER_STUDENT = int(os.getenv("MIN_VALID_SAMPLES_PER_STUDENT", "1"))
YUNET_SCORE_THRESHOLD = float(os.getenv("YUNET_SCORE_THRESHOLD", "0.70"))
YUNET_NMS_THRESHOLD = float(os.getenv("YUNET_NMS_THRESHOLD", "0.30"))
SUPPORTED_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

_log_handlers = {
    "console": {
        "class": "logging.StreamHandler",
        "formatter": "standard",
    }
}
_active_handlers = ["console"]
if not IS_VERCEL:
    _log_handlers["file"] = {
        "class": "logging.handlers.RotatingFileHandler",
        "filename": str(LOGS_ROOT / "attendance_system.log"),
        "maxBytes": 5 * 1024 * 1024,
        "backupCount": 3,
        "formatter": "standard",
        "encoding": "utf-8",
    }
    _active_handlers.append("file")

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "[%(asctime)s] %(levelname)s %(name)s: %(message)s",
        },
    },
    "handlers": _log_handlers,
    "loggers": {
        "attendance": {
            "handlers": _active_handlers,
            "level": "INFO",
            "propagate": False,
        },
    },
}
