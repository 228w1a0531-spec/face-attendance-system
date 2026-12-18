import logging
from django.conf import settings
from django.db import IntegrityError, transaction
from django.utils import timezone
from attendance.models import Attendance, Student
from attendance.services.email_service import send_attendance_notification
from attendance.services.sms_service import send_attendance_sms_notification

logger = logging.getLogger("attendance")


def mark_attendance(student: Student, confidence: float | None = None) -> tuple[Attendance, bool]:
    """Create at most one attendance record per student per calendar day and trigger email + SMS once."""
    today = timezone.localdate()
    try:
        with transaction.atomic():
            defaults = {"status": "PRESENT"}
            if confidence is not None:
                defaults["confidence"] = round(float(confidence), 4)
            record, created = Attendance.objects.get_or_create(
                student=student,
                date=today,
                defaults=defaults,
            )
    except IntegrityError:
        record = Attendance.objects.get(student=student, date=today)
        created = False

    if created:
        logger.info(
            "Marked attendance for %s (%s) on %s (confidence=%s)",
            student.full_name,
            student.student_id,
            today,
            confidence,
        )
        send_attendance_notification(record)
        if getattr(settings, "SMS_AUTO_SEND_ON_PRESENT", True) and student.phone_number:
            send_attendance_sms_notification(record)
        record.refresh_from_db()

    return record, created
