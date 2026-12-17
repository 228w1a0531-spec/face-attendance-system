import logging
from django.conf import settings
from django.core.mail import send_mail
from django.utils import timezone
from attendance.models import Attendance, EmailLog

logger = logging.getLogger("attendance")


def build_attendance_email_content(attendance: Attendance) -> tuple[str, str]:
    student = attendance.student
    local_dt = timezone.localtime(attendance.marked_at)
    subject = "Attendance Marked Successfully"
    body = (
        f"Dear {student.full_name},\n\n"
        "Your attendance has been recorded.\n\n"
        f"Student Name: {student.full_name}\n"
        f"Student ID: {student.student_id}\n"
        f"Attendance Date: {attendance.date.strftime('%d-%m-%Y')}\n"
        f"Attendance Time: {local_dt.strftime('%I:%M:%S %p')}\n"
        f"Attendance Status: {attendance.status}\n\n"
        "Regards,\n"
        "Face Recognition Attendance Monitoring System"
    )
    return subject, body


def _dispatch_email_log(email_log: EmailLog) -> EmailLog:
    email_log.attempts += 1
    try:
        sent_count = send_mail(
            subject=email_log.subject,
            message=email_log.body,
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[email_log.recipient_email],
            fail_silently=False,
        )
        if sent_count > 0:
            email_log.status = "SENT"
            email_log.error_message = ""
            email_log.sent_at = timezone.now()
            email_log.save(update_fields=["status", "error_message", "attempts", "sent_at"])
            if email_log.attendance_id:
                Attendance.objects.filter(pk=email_log.attendance_id).update(email_sent=True)
            logger.info("Attendance email sent to %s", email_log.recipient_email)
        else:
            email_log.status = "FAILED"
            email_log.error_message = "SMTP backend returned 0 messages sent."
            email_log.save(update_fields=["status", "error_message", "attempts"])
    except Exception as exc:
        email_log.status = "FAILED"
        email_log.error_message = str(exc)
        email_log.save(update_fields=["status", "error_message", "attempts"])
        logger.warning("Failed sending attendance email to %s: %s", email_log.recipient_email, exc)
    return email_log


def send_attendance_notification(attendance: Attendance) -> EmailLog | None:
    """Send email notification once for a daily attendance record and persist delivery status."""
    if attendance.email_sent:
        return None
    if EmailLog.objects.filter(attendance=attendance, status="SENT").exists():
        Attendance.objects.filter(pk=attendance.pk).update(email_sent=True)
        return None

    subject, body = build_attendance_email_content(attendance)
    email_log = EmailLog.objects.create(
        attendance=attendance,
        student=attendance.student,
        recipient_email=attendance.student.email,
        subject=subject,
        body=body,
        status="PENDING",
    )
    return _dispatch_email_log(email_log)


def retry_email_log(email_log: EmailLog) -> EmailLog:
    """Retry sending a failed or pending attendance notification."""
    if email_log.status == "SENT":
        return email_log
    return _dispatch_email_log(email_log)
