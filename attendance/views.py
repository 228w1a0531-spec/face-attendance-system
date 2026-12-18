import base64
import csv
from datetime import date, timedelta
from functools import wraps
import hashlib
import hmac
import json
import logging
from pathlib import Path
import threading
import cv2
import numpy as np
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, get_user_model, login
from django.contrib.auth.decorators import login_required
from django.core.files.base import ContentFile
from django.core.paginator import Paginator
from django.db import transaction
from django.db.models import Count, Max, ProtectedError, Q
from django.http import FileResponse, HttpResponse, HttpResponseForbidden, JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.cache import never_cache
from django.views.decorators.http import require_POST

from .forms import (
    AddFaceSamplesForm,
    AdminRegistrationForm,
    StudentEditForm,
    StudentRegistrationForm,
    SystemSettingsForm,
    TeacherRegistrationForm,
)
from .models import (
    Attendance,
    BusTripEvent,
    DatasetProcessingRun,
    EmailLog,
    FaceSample,
    SmsLog,
    Student,
    SystemSettings,
    UnknownDetectionLog,
)
from .services.dataset_processor import DatasetProcessor, import_mapped_students
from .services.embedding_service import (
    aggregate_embeddings,
    calibrate_similarity_threshold,
    rebuild_student_embedding,
)
from .services.email_service import (
    is_smtp_configured,
    retry_email_log,
    send_absent_email_notification,
    send_attendance_notification,
    send_test_email,
)
from .services.face_detection import (
    FaceValidationError,
    make_thumbnail_data_url,
    verify_detector_model,
)
from .services.face_engine import get_face_engine
from .services.face_recognition import verify_recognizer_model
from .services.recognition_service import get_live_recognition_service
from .services.sms_service import (
    is_sms_provider_configured,
    retry_sms_log,
    send_absent_sms_notification,
    send_attendance_sms_notification,
)

logger = logging.getLogger("attendance")
_camera_lock = threading.Lock()


def is_admin_user(user) -> bool:
    return bool(user and user.is_authenticated and (user.is_superuser or user.is_staff))


def admin_required(view_func):
    @login_required
    @wraps(view_func)
    def _wrapped(request, *args, **kwargs):
        if not is_admin_user(request.user):
            return HttpResponseForbidden("Admin permission required. Teacher/User accounts cannot access this resource.")
        return view_func(request, *args, **kwargs)

    return _wrapped


def pwa_manifest(request):
    manifest = {
        "name": "AI School Bus Students Monitoring System",
        "short_name": "AI School Bus",
        "description": "AI School Bus Students Monitoring System with YuNet & SFace boarding/alighting attendance.",
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "background_color": "#0f172a",
        "theme_color": "#2563eb",
        "orientation": "any",
        "icons": [
            {
                "src": "/static/icons/icon-192.png",
                "sizes": "192x192",
                "type": "image/png",
                "purpose": "any maskable",
            },
            {
                "src": "/static/icons/icon-512.png",
                "sizes": "512x512",
                "type": "image/png",
                "purpose": "any maskable",
            },
        ],
    }
    return JsonResponse(manifest, content_type="application/manifest+json")


@never_cache
def pwa_service_worker(request):
    sw_code = """const CACHE_NAME = 'face-attend-shell-v1';
const SHELL_ASSETS = [
  '/static/css/style.css',
  '/static/icons/icon-192.png',
  '/static/icons/icon-512.png'
];

self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(SHELL_ASSETS)).then(() => self.skipWaiting())
  );
});

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    ).then(() => self.clients.claim())
  );
});

self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  const url = new URL(event.request.url);
  if (url.origin !== self.location.origin) return;
  if (url.pathname.startsWith('/static/')) {
    event.respondWith(
      caches.match(event.request).then((cached) => cached || fetch(event.request))
    );
  }
});
"""
    return HttpResponse(sw_code, content_type="application/javascript")


def _models_status() -> dict:
    detector_ok, recognizer_ok = True, True
    detector_msg, recognizer_msg = "Loaded / Verified", "Loaded / Verified"
    try:
        verify_detector_model()
    except Exception as exc:
        detector_ok, detector_msg = False, str(exc)
    try:
        verify_recognizer_model()
    except Exception as exc:
        recognizer_ok, recognizer_msg = False, str(exc)
    return {
        "detector_ok": detector_ok,
        "detector_msg": detector_msg,
        "detector_path": str(settings.FACE_DETECTOR_MODEL),
        "recognizer_ok": recognizer_ok,
        "recognizer_msg": recognizer_msg,
        "recognizer_path": str(settings.FACE_RECOGNIZER_MODEL),
        "both_ready": detector_ok and recognizer_ok,
    }


def _extract_valid_samples_from_uploads(
    uploaded_files,
) -> tuple[list[tuple[str, bytes, list[float], dict, str]], list[str]]:
    """Decode and validate each uploaded image individually, returning valid entries and rejection reasons."""
    engine = get_face_engine()
    valid_entries = []
    rejected_notes = []

    for uploaded in uploaded_files:
        raw = uploaded.read()
        data = np.frombuffer(raw, np.uint8)
        image = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if image is None:
            rejected_notes.append(f"{uploaded.name}: Could not decode image file.")
            continue
        try:
            vec, quality = engine.analyze_image(image)
            thumb = make_thumbnail_data_url(image)
            valid_entries.append((uploaded.name, raw, vec.tolist(), quality, thumb))
        except FaceValidationError as exc:
            rejected_notes.append(f"{uploaded.name}: {exc}")
        except Exception as exc:
            rejected_notes.append(f"{uploaded.name}: {exc}")
    return valid_entries, rejected_notes


def _create_face_sample(
    student: Student,
    filename: str,
    raw: bytes,
    vec_list: list[float],
    quality: dict,
    thumb: str,
) -> FaceSample:
    sample = FaceSample(
        student=student,
        thumbnail_data=thumb,
        source_filename=filename,
        file_hash=hashlib.sha256(raw).hexdigest(),
        embedding=vec_list,
        detection_confidence=quality.get("detection_confidence", 0.0),
        blur_score=quality["blur_score"],
        brightness=quality["brightness"],
        face_width=quality["face_width"],
        face_height=quality["face_height"],
    )
    try:
        sample.image.save(f"{student.student_id}_{filename}", ContentFile(raw), save=False)
    except OSError:
        pass
    sample.save()
    return sample


@login_required
def dashboard(request):
    today = timezone.localdate()
    active_students = Student.objects.filter(is_active=True)
    active_count = active_students.count()
    present_ids = list(
        Attendance.objects.filter(date=today).values_list("student_id", flat=True)
    )
    present_students = active_students.filter(pk__in=present_ids)
    absent_students = active_students.exclude(pk__in=present_ids)

    # 7-day trend for Chart.js
    days = [today - timedelta(days=offset) for offset in range(6, -1, -1)]
    day_counts = {
        row["date"]: row["total"]
        for row in Attendance.objects.filter(date__range=(days[0], days[-1]))
        .values("date")
        .annotate(total=Count("id"))
    }
    chart_labels = [d.strftime("%d %b") for d in days]
    chart_present = [day_counts.get(d, 0) for d in days]
    chart_absent = [max(0, active_count - p) for p in chart_present]

    context = {
        "student_count": active_count,
        "registered_faces_count": FaceSample.objects.count(),
        "enrolled_students_count": active_students.exclude(embedding__isnull=True).count(),
        "today_count": len(present_ids),
        "on_bus_count": Attendance.objects.filter(date=today, bus_status="LOGIN").count(),
        "dropped_off_count": Attendance.objects.filter(date=today, bus_status="LOGOUT").count(),
        "present_students": present_students[:12],
        "absent_count": absent_students.count(),
        "absent_students": absent_students[:12],
        "unknown_today_count": UnknownDetectionLog.objects.filter(detected_at__date=today).count(),
        "unknown_total_count": UnknownDetectionLog.objects.count(),
        "failed_emails_count": EmailLog.objects.filter(status="FAILED").count(),
        "failed_sms_count": SmsLog.objects.filter(status="FAILED").count(),
        "smtp_configured": is_smtp_configured(),
        "sms_provider": settings.SMS_PROVIDER,
        "sms_configured": is_sms_provider_configured(),
        "today_iso": today.isoformat(),
        "is_admin": is_admin_user(request.user),
        "recent": Attendance.objects.select_related("student")[:8],
        "recent_bus_events": BusTripEvent.objects.select_related("student")[:10],
        "latest_run": DatasetProcessingRun.objects.first(),
        "models_status": _models_status(),
        "db_is_ephemeral": getattr(settings, "DB_IS_EPHEMERAL", False),
        "db_backend_label": getattr(settings, "DB_BACKEND_LABEL", "SQLite"),
        "chart_labels_json": json.dumps(chart_labels),
        "chart_present_json": json.dumps(chart_present),
        "chart_absent_json": json.dumps(chart_absent),
    }
    return render(request, "attendance/dashboard.html", context)


@login_required
def student_list(request):
    query = request.GET.get("q", "").strip()
    status_filter = request.GET.get("status", "all")

    qs = Student.objects.all().order_by("student_id")
    if query:
        qs = qs.filter(
            Q(student_id__icontains=query)
            | Q(full_name__icontains=query)
            | Q(email__icontains=query)
            | Q(phone_number__icontains=query)
            | Q(folder_name__icontains=query)
        )
    if status_filter == "enrolled":
        qs = qs.exclude(embedding__isnull=True)
    elif status_filter == "unenrolled":
        qs = qs.filter(embedding__isnull=True)
    elif status_filter == "active":
        qs = qs.filter(is_active=True)
    elif status_filter == "inactive":
        qs = qs.filter(is_active=False)

    paginator = Paginator(qs, 15)
    page_obj = paginator.get_page(request.GET.get("page"))
    return render(
        request,
        "attendance/students.html",
        {
            "page_obj": page_obj,
            "query": query,
            "status_filter": status_filter,
        },
    )


@login_required
def register_student(request):
    cfg = SystemSettings.get_solo()
    min_required = max(1, int(cfg.min_valid_samples_per_student))
    if request.method == "POST":
        form = StudentRegistrationForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                uploaded_files = form.cleaned_data["face_images"]
                valid_entries, rejected_notes = _extract_valid_samples_from_uploads(uploaded_files)
                if len(valid_entries) < min_required:
                    details = " | ".join(rejected_notes[:3])
                    raise ValueError(
                        f"At least {min_required} valid face image(s) required; "
                        f"only {len(valid_entries)} passed. {details}"
                    )

                embedding = aggregate_embeddings([entry[2] for entry in valid_entries])
                with transaction.atomic():
                    student = form.save(commit=False)
                    student.embedding = embedding
                    student.valid_sample_count = len(valid_entries)
                    student.save()
                    for filename, raw, vec_list, quality, thumb in valid_entries:
                        _create_face_sample(student, filename, raw, vec_list, quality, thumb)
                get_live_recognition_service().invalidate_cache()
                msg = (
                    f"{student.full_name} ({student.student_id}) enrolled with "
                    f"{len(valid_entries)} validated face sample(s)."
                )
                if rejected_notes:
                    msg += f" Skipped {len(rejected_notes)} invalid image(s): {'; '.join(rejected_notes[:2])}"
                messages.success(request, msg)
                return redirect("student_list")
            except Exception as exc:
                form.add_error(None, str(exc))
    else:
        form = StudentRegistrationForm()
    return render(
        request,
        "attendance/register.html",
        {"form": form, "min_samples": min_required},
    )


@login_required
def edit_student(request, pk: int):
    student = get_object_or_404(Student, pk=pk)
    if request.method == "POST":
        form = StudentEditForm(request.POST, instance=student)
        if form.is_valid():
            form.save()
            get_live_recognition_service().invalidate_cache()
            messages.success(request, f"Updated profile for {student.full_name} ({student.student_id}).")
            return redirect("student_list")
    else:
        form = StudentEditForm(instance=student)
    return render(
        request,
        "attendance/student_edit.html",
        {"form": form, "student": student},
    )


@login_required
def student_samples(request, pk: int):
    student = get_object_or_404(Student, pk=pk)
    if request.method == "POST":
        form = AddFaceSamplesForm(request.POST, request.FILES)
        if form.is_valid():
            try:
                uploaded_files = form.cleaned_data["face_images"]
                valid_entries, rejected_notes = _extract_valid_samples_from_uploads(uploaded_files)
                if not valid_entries:
                    raise ValueError(f"No uploaded images passed validation: {'; '.join(rejected_notes[:3])}")
                with transaction.atomic():
                    for filename, raw, vec_list, quality, thumb in valid_entries:
                        _create_face_sample(student, filename, raw, vec_list, quality, thumb)
                    rebuild_student_embedding(student)
                get_live_recognition_service().invalidate_cache()
                msg = f"Added {len(valid_entries)} valid face sample(s) for {student.full_name}."
                if rejected_notes:
                    msg += f" Rejected {len(rejected_notes)}: {'; '.join(rejected_notes[:2])}"
                messages.success(request, msg)
                return redirect("student_samples", pk=student.pk)
            except Exception as exc:
                form.add_error(None, str(exc))
    else:
        form = AddFaceSamplesForm()

    samples = student.face_samples.all().order_by("-created_at")
    return render(
        request,
        "attendance/student_samples.html",
        {"student": student, "samples": samples, "form": form},
    )


@admin_required
@require_POST
def delete_face_sample(request, pk: int, sample_id: int):
    student = get_object_or_404(Student, pk=pk)
    sample = get_object_or_404(FaceSample, pk=sample_id, student=student)
    if sample.image:
        sample.image.delete(save=False)
    sample.delete()
    rebuild_student_embedding(student)
    get_live_recognition_service().invalidate_cache()
    messages.info(request, f"Removed face sample and updated embedding for {student.full_name}.")
    return redirect("student_samples", pk=student.pk)


@admin_required
@require_POST
def delete_student_biometrics(request, pk: int):
    student = get_object_or_404(Student, pk=pk)
    samples = list(student.face_samples.all())
    removed_count = len(samples)
    for sample in samples:
        if sample.image:
            sample.image.delete(save=False)
    student.face_samples.all().delete()
    student.embedding = None
    student.valid_sample_count = 0
    student.save(update_fields=["embedding", "valid_sample_count", "updated_at"])
    get_live_recognition_service().invalidate_cache()
    messages.success(
        request,
        f"Deleted {removed_count} biometric sample(s) and cleared embedding for {student.full_name}.",
    )
    return redirect("student_list")


@admin_required
@require_POST
def toggle_student_active(request, pk: int):
    student = get_object_or_404(Student, pk=pk)
    student.is_active = not student.is_active
    student.save(update_fields=["is_active", "updated_at"])
    get_live_recognition_service().invalidate_cache()
    state = "activated" if student.is_active else "deactivated"
    messages.info(request, f"Student {student.full_name} ({student.student_id}) {state}.")
    return redirect("student_list")


@admin_required
@require_POST
def delete_student(request, pk: int):
    student = get_object_or_404(Student, pk=pk)
    for sample in student.face_samples.all():
        if sample.image:
            sample.image.delete(save=False)
    try:
        name = f"{student.full_name} ({student.student_id})"
        student.delete()
        get_live_recognition_service().invalidate_cache()
        messages.success(request, f"Deleted student {name}.")
    except ProtectedError:
        messages.error(
            request,
            f"Cannot delete {student.full_name} because attendance history exists. "
            "Use Deactivate or Delete Biometrics instead.",
        )
    return redirect("student_list")


@login_required
def dataset_enrollment(request):
    cfg = SystemSettings.get_solo()
    models_status = _models_status()

    if request.method == "POST":
        action = request.POST.get("action")
        try:
            if action == "sync_mapping":
                summary = import_mapped_students()
                messages.success(
                    request,
                    f"Mapped students synced (created: {summary['created']}, updated: {summary['updated']}).",
                )
            elif action in {"process_resume", "process_fresh", "process_force"}:
                processor = DatasetProcessor(dataset_dir=cfg.dataset_dir)
                run = processor.process(
                    resume=(action == "process_resume"),
                    force=(action == "process_force"),
                )
                get_live_recognition_service().invalidate_cache()
                messages.success(
                    request,
                    f"Dataset run #{run.pk} completed: {run.total_valid_images} valid, "
                    f"{run.total_rejected_images} rejected across {run.total_folders} folders.",
                )
                return redirect("dataset_report")
            elif action == "calibrate":
                cal = calibrate_similarity_threshold(save=True)
                messages.success(
                    request,
                    f"Calibrated threshold set to {cal['recommended_threshold']} "
                    f"(balanced accuracy {cal['balanced_accuracy']:.2%}).",
                )
        except Exception as exc:
            messages.error(request, f"Operation failed: {exc}")
        return redirect("dataset_enrollment")

    discovered_folders = []
    scan_error = None
    dataset_path = Path(cfg.dataset_dir)
    if dataset_path.exists():
        try:
            processor = DatasetProcessor(dataset_dir=dataset_path)
            discovered_folders = processor.scan_folders()
        except Exception as exc:
            scan_error = str(exc)
    else:
        scan_error = f"Dataset directory not found: {dataset_path}"

    interrupted_run = DatasetProcessingRun.objects.filter(
        status__in=["INTERRUPTED", "RUNNING"]
    ).first()

    return render(
        request,
        "attendance/dataset_enrollment.html",
        {
            "cfg": cfg,
            "models_status": models_status,
            "discovered_folders": discovered_folders,
            "scan_error": scan_error,
            "interrupted_run": interrupted_run,
            "latest_run": DatasetProcessingRun.objects.first(),
        },
    )


@login_required
def dataset_report(request):
    runs = DatasetProcessingRun.objects.all()[:20]
    run_id = request.GET.get("run")
    run = (
        get_object_or_404(DatasetProcessingRun, pk=run_id)
        if run_id
        else DatasetProcessingRun.objects.first()
    )
    status_filter = request.GET.get("status", "all")
    query = request.GET.get("q", "").strip()

    page_obj = None
    rejected_count = 0
    if run:
        qs = run.image_results.select_related("student")
        rejected_count = qs.filter(status="REJECTED").count()
        if status_filter in {"VALID", "REJECTED"}:
            qs = qs.filter(status=status_filter)
        if query:
            qs = qs.filter(
                Q(folder_name__icontains=query)
                | Q(filename__icontains=query)
                | Q(rejection_reason__icontains=query)
                | Q(student__full_name__icontains=query)
            )
        page_obj = Paginator(qs, 25).get_page(request.GET.get("page"))

    return render(
        request,
        "attendance/dataset_report.html",
        {
            "runs": runs,
            "run": run,
            "page_obj": page_obj,
            "rejected_count": rejected_count,
            "status_filter": status_filter,
            "query": query,
        },
    )


@login_required
def dataset_report_csv(request, run_id: int):
    run = get_object_or_404(DatasetProcessingRun, pk=run_id)
    if run.report_csv_path and Path(run.report_csv_path).exists():
        return FileResponse(
            open(run.report_csv_path, "rb"),
            as_attachment=True,
            filename=Path(run.report_csv_path).name,
        )
    processor = DatasetProcessor(dataset_dir=run.dataset_path)
    csv_path = processor._write_csv_report(run)
    run.report_csv_path = str(csv_path)
    run.save(update_fields=["report_csv_path"])
    return FileResponse(
        open(csv_path, "rb"),
        as_attachment=True,
        filename=csv_path.name,
    )


@login_required
def camera_page(request):
    cfg = SystemSettings.get_solo()
    today = timezone.localdate()
    return render(
        request,
        "attendance/camera.html",
        {
            "cfg": cfg,
            "models_status": _models_status(),
            "enrolled_count": Student.objects.filter(is_active=True).exclude(embedding__isnull=True).count(),
            "today_marked": Attendance.objects.filter(date=today).select_related("student")[:10],
            "is_cloud": bool(settings.IS_VERCEL or settings.IS_RENDER),
        },
    )


@login_required
def camera_status(request):
    return JsonResponse(get_live_recognition_service().latest_status)


@login_required
@require_POST
def recognize_frame_api(request):
    """Browser-camera recognition endpoint compatible with local, Render, and Vercel deployments."""
    raw_bytes = None
    if "frame" in request.FILES:
        raw_bytes = request.FILES["frame"].read()
    elif request.content_type and "application/json" in request.content_type:
        try:
            payload = json.loads(request.body.decode("utf-8"))
            data_url = payload.get("image", "")
            if "," in data_url:
                data_url = data_url.split(",", 1)[1]
            raw_bytes = base64.b64decode(data_url)
        except Exception:
            return JsonResponse({"error": "Invalid image JSON payload."}, status=400)

    if not raw_bytes:
        return JsonResponse({"error": "No frame provided."}, status=400)

    frame = cv2.imdecode(np.frombuffer(raw_bytes, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        return JsonResponse({"error": "Could not decode frame image."}, status=400)

    h, w = frame.shape[:2]
    try:
        detections = get_live_recognition_service().process_frame(frame, persist=True)
    except FileNotFoundError as exc:
        return JsonResponse({"error": str(exc)}, status=503)
    except Exception as exc:
        logger.exception("Browser frame recognition error")
        return JsonResponse({"error": str(exc)}, status=500)

    return JsonResponse(
        {
            "frame_width": w,
            "frame_height": h,
            "detections": [
                {
                    "bbox": list(det.bbox),
                    "status": det.status,
                    "student_id": det.student_id or "-",
                    "student_name": det.student_name or "Unknown Person",
                    "similarity": round(det.similarity, 3),
                    "threshold": round(det.threshold, 3),
                    "attendance_marked": det.attendance_marked,
                    "consecutive_hits": det.consecutive_hits,
                    "required_hits": det.required_hits,
                    "bus_event": det.bus_event,
                    "current_bus_status": det.current_bus_status,
                    "wait_seconds": det.wait_seconds,
                }
                for det in detections
            ],
        }
    )


def _generate_frames():
    cfg = SystemSettings.get_solo()
    service = get_live_recognition_service()
    camera = cv2.VideoCapture(cfg.camera_index, cv2.CAP_DSHOW)
    if not camera.isOpened():
        camera = cv2.VideoCapture(cfg.camera_index)
    if not camera.isOpened():
        camera.release()
        return

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break

            detections = service.process_frame(frame, persist=True)
            for det in detections:
                x, y, bw, bh = det.bbox
                if det.status == "RECOGNIZED":
                    color = (0, 180, 0)
                    label = f"{det.student_name} | {det.student_id} | {det.similarity:.2f} | PRESENT"
                elif det.status == "CONFIRMING":
                    color = (0, 165, 255)
                    label = (
                        f"{det.student_name} | {det.similarity:.2f} | "
                        f"Confirming ({det.consecutive_hits}/{det.required_hits})"
                    )
                else:
                    color = (0, 0, 255)
                    label = f"Unknown Person ({det.similarity:.2f})"

                cv2.rectangle(frame, (x, y), (x + bw, y + bh), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (x, max(25, y - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                )

            ok, buffer = cv2.imencode(".jpg", frame)
            if ok:
                yield (
                    b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
                    + buffer.tobytes()
                    + b"\r\n"
                )
    finally:
        camera.release()


@login_required
@never_cache
def video_feed(request):
    if not _camera_lock.acquire(blocking=False):
        return StreamingHttpResponse(
            b"Camera is already in use. Close the other camera tab.",
            content_type="text/plain",
            status=409,
        )

    def stream():
        try:
            yield from _generate_frames()
        finally:
            _camera_lock.release()

    return StreamingHttpResponse(
        stream(), content_type="multipart/x-mixed-replace; boundary=frame"
    )


@login_required
def attendance_list(request):
    query = request.GET.get("q", "").strip()
    date_str = request.GET.get("date", "").strip()
    email_filter = request.GET.get("email", "all")

    qs = Attendance.objects.select_related("student").order_by("-date", "-marked_at")
    if query:
        qs = qs.filter(
            Q(student__student_id__icontains=query)
            | Q(student__full_name__icontains=query)
            | Q(student__email__icontains=query)
        )
    if date_str:
        qs = qs.filter(date=date_str)
    if email_filter == "sent":
        qs = qs.filter(email_sent=True)
    elif email_filter == "pending":
        qs = qs.filter(email_sent=False)

    page_obj = Paginator(qs, 20).get_page(request.GET.get("page"))
    return render(
        request,
        "attendance/attendance_list.html",
        {
            "page_obj": page_obj,
            "query": query,
            "selected_date": date_str,
            "email_filter": email_filter,
        },
    )


@login_required
def attendance_reports(request):
    today = timezone.localdate()
    start_str = request.GET.get("start", "").strip()
    end_str = request.GET.get("end", "").strip()
    query = request.GET.get("q", "").strip()

    try:
        start_date = date.fromisoformat(start_str) if start_str else (today - timedelta(days=30))
    except ValueError:
        start_date = today - timedelta(days=30)
    try:
        end_date = date.fromisoformat(end_str) if end_str else today
    except ValueError:
        end_date = today

    records = Attendance.objects.filter(date__range=(start_date, end_date))
    total_recorded_days = records.values("date").distinct().count()
    active_student_count = Student.objects.filter(is_active=True).count()

    students_qs = Student.objects.filter(is_active=True).order_by("student_id")
    if query:
        students_qs = students_qs.filter(
            Q(student_id__icontains=query) | Q(full_name__icontains=query)
        )
    student_counts = {
        row["student_id"]: row
        for row in records.values("student_id").annotate(
            present_days=Count("id"),
            last_date=Max("date"),
        )
    }
    student_rows = []
    for st in students_qs:
        info = student_counts.get(st.pk, {})
        present_days = info.get("present_days", 0)
        pct = (present_days / total_recorded_days * 100.0) if total_recorded_days else 0.0
        student_rows.append(
            {
                "student": st,
                "present_days": present_days,
                "absent_days": max(0, total_recorded_days - present_days),
                "attendance_pct": round(pct, 1),
                "last_date": info.get("last_date"),
            }
        )

    date_rows = []
    for row in (
        records.values("date")
        .annotate(present_count=Count("id"), emails_sent=Count("id", filter=Q(email_sent=True)))
        .order_by("-date")
    ):
        absent_count = max(0, active_student_count - row["present_count"])
        date_rows.append(
            {
                "date": row["date"],
                "present_count": row["present_count"],
                "absent_count": absent_count,
                "emails_sent": row["emails_sent"],
            }
        )

    return render(
        request,
        "attendance/attendance_reports.html",
        {
            "start_date": start_date.isoformat(),
            "end_date": end_date.isoformat(),
            "query": query,
            "total_recorded_days": total_recorded_days,
            "student_rows": student_rows,
            "date_rows": date_rows,
        },
    )


@login_required
def attendance_report_csv(request):
    start_str = request.GET.get("start", "").strip()
    end_str = request.GET.get("end", "").strip()
    qs = Attendance.objects.select_related("student").order_by("-date", "student__student_id")
    if start_str and end_str:
        qs = qs.filter(date__range=(start_str, end_str))

    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="attendance_report.csv"'
    writer = csv.writer(response)
    writer.writerow(["Date", "Student ID", "Student Name", "Email", "Bus Status", "Login Time", "Logout Time", "Trips", "Status", "Confidence", "Email Sent"])
    for rec in qs:
        login_dt = rec.login_at or rec.marked_at
        writer.writerow([
            rec.date.isoformat(),
            rec.student.student_id,
            rec.student.full_name,
            rec.student.email,
            rec.bus_status,
            timezone.localtime(login_dt).strftime("%H:%M:%S") if login_dt else "",
            timezone.localtime(rec.logout_at).strftime("%H:%M:%S") if rec.logout_at else "",
            rec.trip_count,
            rec.status,
            f"{rec.confidence:.4f}" if rec.confidence is not None else "",
            "Yes" if rec.email_sent else "No",
        ])
    return response


@login_required
def email_logs(request):
    status_filter = request.GET.get("status", "all")
    query = request.GET.get("q", "").strip()

    qs = EmailLog.objects.select_related("student", "attendance").order_by("-created_at")
    if status_filter in {"SENT", "FAILED", "PENDING"}:
        qs = qs.filter(status=status_filter)
    if query:
        qs = qs.filter(
            Q(recipient_email__icontains=query)
            | Q(student__full_name__icontains=query)
            | Q(student__student_id__icontains=query)
        )

    page_obj = Paginator(qs, 20).get_page(request.GET.get("page"))
    return render(
        request,
        "attendance/email_logs.html",
        {
            "page_obj": page_obj,
            "status_filter": status_filter,
            "query": query,
            "smtp_configured": is_smtp_configured(),
        },
    )


@login_required
@require_POST
def retry_email_view(request, pk: int):
    log = get_object_or_404(EmailLog, pk=pk)
    updated = retry_email_log(log)
    if updated.status == "SENT":
        messages.success(request, f"Email successfully sent to {updated.recipient_email}.")
    else:
        messages.error(request, f"Retry failed for {updated.recipient_email}: {updated.error_message}")
    return redirect("email_logs")


@login_required
def absent_students_list(request):
    today = timezone.localdate()
    date_str = request.GET.get("date", "").strip()
    query = request.GET.get("q", "").strip()
    try:
        selected_date = date.fromisoformat(date_str) if date_str else today
    except ValueError:
        selected_date = today

    present_ids = set(
        Attendance.objects.filter(date=selected_date).values_list("student_id", flat=True)
    )
    qs = Student.objects.filter(is_active=True).exclude(pk__in=present_ids).order_by("student_id")
    if query:
        qs = qs.filter(
            Q(student_id__icontains=query)
            | Q(full_name__icontains=query)
            | Q(email__icontains=query)
            | Q(phone_number__icontains=query)
        )

    sent_email_ids = set(
        EmailLog.objects.filter(
            notification_type="ABSENT", target_date=selected_date, status="SENT"
        ).values_list("student_id", flat=True)
    )
    sent_sms_ids = set(
        SmsLog.objects.filter(
            notification_type="ABSENT", target_date=selected_date, status__in=["SENT", "SIMULATED"]
        ).values_list("student_id", flat=True)
    )

    paginator = Paginator(qs, 20)
    page_obj = paginator.get_page(request.GET.get("page"))
    for st in page_obj:
        st.absent_email_sent = st.pk in sent_email_ids
        st.absent_sms_sent = st.pk in sent_sms_ids

    return render(
        request,
        "attendance/absent_students.html",
        {
            "page_obj": page_obj,
            "selected_date": selected_date.isoformat(),
            "query": query,
            "absent_total": qs.count(),
            "present_total": len(present_ids),
            "smtp_configured": is_smtp_configured(),
            "sms_provider": settings.SMS_PROVIDER,
            "sms_configured": is_sms_provider_configured(),
        },
    )


@login_required
@require_POST
def notify_absent_student(request, pk: int):
    student = get_object_or_404(Student, pk=pk)
    channel = request.POST.get("channel", "email")
    date_str = request.POST.get("date", "").strip()
    try:
        target_date = date.fromisoformat(date_str) if date_str else timezone.localdate()
    except ValueError:
        target_date = timezone.localdate()

    if channel in {"email", "both"}:
        elog = send_absent_email_notification(student, target_date=target_date)
        if elog.status == "SENT":
            messages.success(request, f"Absent alert email sent to {student.full_name} ({elog.recipient_email}).")
        else:
            messages.error(request, f"Absent email failed for {student.full_name}: {elog.error_message}")

    if channel in {"sms", "both"}:
        slog = send_absent_sms_notification(student, target_date=target_date)
        if slog.status == "SENT":
            messages.success(request, f"Absent SMS sent to {student.full_name} ({slog.phone_number}).")
        elif slog.status == "SIMULATED":
            messages.info(request, f"Absent SMS simulated for {student.full_name} ({slog.phone_number}). Configure SMS_PROVIDER for real carrier SMS.")
        else:
            messages.error(request, f"Absent SMS failed for {student.full_name}: {slog.error_message}")

    next_url = request.POST.get("next", "")
    if next_url == "dashboard":
        return redirect("dashboard")
    return redirect(f"{redirect('absent_students').url}?date={target_date.isoformat()}")


@login_required
@require_POST
def notify_all_absent(request):
    channel = request.POST.get("channel", "email")
    date_str = request.POST.get("date", "").strip()
    try:
        target_date = date.fromisoformat(date_str) if date_str else timezone.localdate()
    except ValueError:
        target_date = timezone.localdate()

    present_ids = Attendance.objects.filter(date=target_date).values_list("student_id", flat=True)
    absent_students = list(Student.objects.filter(is_active=True).exclude(pk__in=present_ids))

    email_sent, email_failed = 0, 0
    sms_sent, sms_sim, sms_failed = 0, 0, 0
    for st in absent_students:
        if channel in {"email", "both"}:
            elog = send_absent_email_notification(st, target_date=target_date)
            if elog.status == "SENT":
                email_sent += 1
            else:
                email_failed += 1
        if channel in {"sms", "both"}:
            if not st.phone_number:
                sms_failed += 1
                continue
            slog = send_absent_sms_notification(st, target_date=target_date)
            if slog.status == "SENT":
                sms_sent += 1
            elif slog.status == "SIMULATED":
                sms_sim += 1
            else:
                sms_failed += 1

    parts = []
    if channel in {"email", "both"}:
        parts.append(f"Emails -> Sent: {email_sent}, Failed: {email_failed}")
    if channel in {"sms", "both"}:
        parts.append(f"SMS -> Sent: {sms_sent}, Simulated: {sms_sim}, Failed/Missing Phone: {sms_failed}")
    messages.info(request, f"Absent notifications ({target_date.isoformat()}): " + " | ".join(parts))
    return redirect(f"{redirect('absent_students').url}?date={target_date.isoformat()}")


@login_required
@require_POST
def notify_present_attendance(request, pk: int):
    record = get_object_or_404(Attendance.objects.select_related("student"), pk=pk)
    channel = request.POST.get("channel", "email")

    if channel in {"email", "both"}:
        # Allow explicit resend even if an earlier attempt failed
        if record.email_sent:
            messages.info(request, f"Present email already sent for {record.student.full_name}.")
        else:
            elog = send_attendance_notification(record)
            if elog and elog.status == "SENT":
                messages.success(request, f"Present email sent to {record.student.email}.")
            elif elog:
                messages.error(request, f"Present email failed: {elog.error_message}")

    if channel in {"sms", "both"}:
        if not record.student.phone_number:
            messages.error(request, f"{record.student.full_name} has no mobile number configured.")
        elif record.sms_sent:
            messages.info(request, f"Present SMS already sent for {record.student.full_name}.")
        else:
            slog = send_attendance_sms_notification(record)
            if slog and slog.status == "SENT":
                messages.success(request, f"Present SMS sent to {slog.phone_number}.")
            elif slog and slog.status == "SIMULATED":
                messages.info(request, f"Present SMS simulated for {slog.phone_number} (SMS_PROVIDER=console).")
            elif slog:
                messages.error(request, f"Present SMS failed: {slog.error_message}")

    return redirect("attendance_list")


@login_required
def sms_logs(request):
    status_filter = request.GET.get("status", "all")
    query = request.GET.get("q", "").strip()

    qs = SmsLog.objects.select_related("student", "attendance").order_by("-created_at")
    if status_filter in {"SENT", "SIMULATED", "FAILED", "PENDING"}:
        qs = qs.filter(status=status_filter)
    if query:
        qs = qs.filter(
            Q(phone_number__icontains=query)
            | Q(student__full_name__icontains=query)
            | Q(student__student_id__icontains=query)
        )

    page_obj = Paginator(qs, 20).get_page(request.GET.get("page"))
    return render(
        request,
        "attendance/sms_logs.html",
        {
            "page_obj": page_obj,
            "status_filter": status_filter,
            "query": query,
            "sms_provider": settings.SMS_PROVIDER,
            "sms_configured": is_sms_provider_configured(),
        },
    )


@login_required
@require_POST
def retry_sms_view(request, pk: int):
    log = get_object_or_404(SmsLog, pk=pk)
    updated = retry_sms_log(log)
    if updated.status == "SENT":
        messages.success(request, f"SMS sent to {updated.phone_number}.")
    elif updated.status == "SIMULATED":
        messages.info(request, f"SMS simulated for {updated.phone_number} (SMS_PROVIDER=console).")
    else:
        messages.error(request, f"SMS retry failed for {updated.phone_number}: {updated.error_message}")
    return redirect("sms_logs")


@admin_required
def system_settings_view(request):
    cfg = SystemSettings.get_solo()
    if request.method == "POST":
        form = SystemSettingsForm(request.POST, instance=cfg)
        if form.is_valid():
            form.save()
            get_live_recognition_service().invalidate_cache()
            messages.success(request, "System settings updated.")
            return redirect("system_settings")
    else:
        form = SystemSettingsForm(instance=cfg)

    return render(
        request,
        "attendance/system_settings.html",
        {
            "form": form,
            "cfg": cfg,
            "models_status": _models_status(),
            "db_is_ephemeral": getattr(settings, "DB_IS_EPHEMERAL", False),
            "db_backend_label": getattr(settings, "DB_BACKEND_LABEL", "SQLite"),
            "session_engine": getattr(settings, "SESSION_ENGINE", ""),
            "admin_code_configured": bool(getattr(settings, "ADMIN_REGISTRATION_CODE", "")),
            "smtp_info": {
                "backend": settings.EMAIL_BACKEND,
                "host": settings.EMAIL_HOST,
                "port": settings.EMAIL_PORT,
                "use_tls": settings.EMAIL_USE_TLS,
                "user": settings.EMAIL_HOST_USER or "(not set)",
                "password_configured": is_smtp_configured(),
            },
            "sms_info": {
                "provider": settings.SMS_PROVIDER,
                "configured": is_sms_provider_configured(),
                "auto_on_present": settings.SMS_AUTO_SEND_ON_PRESENT,
                "country_code": settings.DEFAULT_COUNTRY_CODE,
            },
        },
    )


@admin_required
@require_POST
def test_email_view(request):
    recipient = request.POST.get("test_email", "").strip()
    if not recipient:
        messages.error(request, "Enter a recipient email address to send a test email.")
        return redirect("system_settings")
    ok, detail = send_test_email(recipient)
    if ok:
        messages.success(request, f"Test email sent to {recipient}. {detail}")
    else:
        messages.error(request, f"Test email failed: {detail}")
    return redirect("system_settings")


def role_login_view(request, default_role: str = "user"):
    if request.user.is_authenticated:
        return redirect("dashboard")

    active_role = request.POST.get("login_role") or request.GET.get("role") or default_role
    if active_role not in {"user", "admin"}:
        active_role = "user"
    error_message = ""
    next_url = request.POST.get("next") or request.GET.get("next") or ""

    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")
        user = authenticate(request, username=username, password=password)
        if user is None:
            error_message = "Invalid username or password."
        elif not user.is_active:
            error_message = "This account is inactive."
        elif active_role == "admin" and not is_admin_user(user):
            error_message = "This account is a Teacher/User account. Please sign in via Teacher / User Login."
        elif active_role == "user" and is_admin_user(user):
            error_message = "This is an Admin account. Please sign in via Admin Login."
        else:
            login(request, user)
            return redirect(next_url or "dashboard")

    return render(
        request,
        "attendance/login.html",
        {
            "active_role": active_role,
            "error_message": error_message,
            "next": next_url,
        },
    )


def user_register_view(request):
    if request.method == "POST":
        form = TeacherRegistrationForm(request.POST)
        if form.is_valid():
            User = get_user_model()
            User.objects.create_user(
                username=form.cleaned_data["username"],
                first_name=form.cleaned_data["first_name"],
                email=form.cleaned_data["email"],
                password=form.cleaned_data["password"],
                is_staff=False,
                is_superuser=False,
            )
            messages.success(request, "Teacher / User account registered! Please sign in via Teacher Login.")
            return redirect("user_login")
    else:
        form = TeacherRegistrationForm()
    return render(request, "attendance/register_user.html", {"form": form})


def admin_register_view(request):
    User = get_user_model()
    admin_exists = User.objects.filter(Q(is_superuser=True) | Q(is_staff=True)).exists()
    configured_code = getattr(settings, "ADMIN_REGISTRATION_CODE", "")
    viewer_is_admin = is_admin_user(request.user)
    registration_open = viewer_is_admin or (not admin_exists) or bool(configured_code)

    if request.method == "POST":
        form = AdminRegistrationForm(request.POST)
        if not registration_open:
            form.add_error(
                None,
                "Admin registration is restricted. Sign in as an existing Admin or configure ADMIN_REGISTRATION_CODE in .env.",
            )
        elif form.is_valid():
            provided_code = form.cleaned_data.get("admin_code", "").strip()
            if not viewer_is_admin and admin_exists:
                if not configured_code or not hmac.compare_digest(provided_code, configured_code):
                    form.add_error("admin_code", "Invalid Admin Authorization Code.")
            if not form.errors:
                User.objects.create_superuser(
                    username=form.cleaned_data["username"],
                    first_name=form.cleaned_data["first_name"],
                    email=form.cleaned_data["email"],
                    password=form.cleaned_data["password"],
                )
                messages.success(request, "Admin account registered successfully.")
                return redirect("user_management" if viewer_is_admin else "admin_login")
    else:
        form = AdminRegistrationForm()

    return render(
        request,
        "attendance/register_admin.html",
        {
            "form": form,
            "viewer_is_admin": viewer_is_admin,
            "admin_exists": admin_exists,
            "code_required": (not viewer_is_admin and admin_exists),
            "registration_open": registration_open,
        },
    )


@admin_required
def user_management_view(request):
    User = get_user_model()
    users = User.objects.all().order_by("-is_superuser", "-is_staff", "username")
    return render(request, "attendance/user_management.html", {"users": users})


@admin_required
@require_POST
def delete_user_account(request, pk: int):
    User = get_user_model()
    target = get_object_or_404(User, pk=pk)
    if target.pk == request.user.pk:
        messages.error(request, "You cannot delete your own active session account.")
        return redirect("user_management")
    if target.is_superuser and User.objects.filter(is_superuser=True).count() <= 1:
        messages.error(request, "Cannot delete the last remaining Admin account.")
        return redirect("user_management")
    uname = target.username
    target.delete()
    messages.info(request, f"Deleted account '{uname}'.")
    return redirect("user_management")


@login_required
def bus_trip_logs(request):
    date_str = request.GET.get("date", "").strip()
    event_filter = request.GET.get("event", "all").upper()
    query = request.GET.get("q", "").strip()

    qs = BusTripEvent.objects.select_related("student", "attendance").order_by("-occurred_at", "-id")
    if date_str:
        qs = qs.filter(event_date=date_str)
    if event_filter in {"LOGIN", "LOGOUT"}:
        qs = qs.filter(event_type=event_filter)
    if query:
        qs = qs.filter(
            Q(student__student_id__icontains=query)
            | Q(student__full_name__icontains=query)
        )

    page_obj = Paginator(qs, 25).get_page(request.GET.get("page"))
    return render(
        request,
        "attendance/bus_trip_logs.html",
        {
            "page_obj": page_obj,
            "selected_date": date_str,
            "event_filter": event_filter,
            "query": query,
            "gap_seconds": SystemSettings.get_solo().bus_scan_gap_seconds,
        },
    )
