from datetime import date
import logging
from django.conf import settings
from django.core.mail import send_mail
from django.utils import timezone
from attendance.models import Attendance, EmailLog, Student

logger = logging.getLogger("attendance")

_PLACEHOLDER_USERS = {"", "yourgmail@gmail.com"}
_PLACEHOLDER_PASSWORDS = {"", "your-16-character-app-password"}


def is_using_smtp_backend() -> bool:
    return settings.EMAIL_BACKEND.endswith("smtp.EmailBackend")


def is_smtp_configured() -> bool:
    if not is_using_smtp_backend():
        return True
    user = (settings.EMAIL_HOST_USER or "").strip()
    password = (settings.EMAIL_HOST_PASSWORD or "").strip()
    return user not in _PLACEHOLDER_USERS and password not in _PLACEHOLDER_PASSWORDS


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
        f"Attendance Status: {attendance.status}\n"
        "Bus Status: LOGIN (Boarded School Bus)\n\n"
        "Regards,\n"
        "AI School Bus Students Monitoring System"
    )
    return subject, body


def build_absent_email_content(student: Student, target_date: date) -> tuple[str, str]:
    subject = f"Attendance Alert: Marked Absent ({target_date.strftime('%d-%m-%Y')})"
    body = (
        f"Dear {student.full_name},\n\n"
        "You have not been marked present for today's school bus session.\n\n"
        f"Student Name: {student.full_name}\n"
        f"Student ID: {student.student_id}\n"
        f"Date: {target_date.strftime('%d-%m-%Y')}\n"
        "Attendance Status: ABSENT\n\n"
        "If this is an error, please contact your school teacher or administrator.\n\n"
        "Regards,\n"
        "AI School Bus Students Monitoring System"
    )
    return subject, body


def build_bus_event_email_content(attendance: Attendance, event_type: str, event_time=None) -> tuple[str, str]:
    student = attendance.student
    local_dt = timezone.localtime(event_time or timezone.now())
    if event_type == "LOGOUT":
        subject = "School Bus Logout Alert: Student Dropped Off"
        action_line = "has exited / logged out from the school bus."
        status_label = "LOGOUT (Dropped Off)"
    else:
        subject = "School Bus Login Alert: Student Boarded"
        action_line = "has boarded / logged in to the school bus."
        status_label = "LOGIN (Boarded School Bus)"
    body = (
        f"Dear {student.full_name},\n\n"
        f"Student {student.full_name} {action_line}\n\n"
        f"Student Name: {student.full_name}\n"
        f"Student ID: {student.student_id}\n"
        f"Date: {attendance.date.strftime('%d-%m-%Y')}\n"
        f"Time: {local_dt.strftime('%I:%M:%S %p')}\n"
        f"Bus Status: {status_label}\n"
        f"Trip Count Today: {attendance.trip_count}\n\n"
        "Regards,\n"
        "AI School Bus Students Monitoring System"
    )
    return subject, body


def _dispatch_email_log(email_log: EmailLog) -> EmailLog:
    email_log.attempts += 1

    if is_using_smtp_backend():
        if not is_smtp_configured():
            email_log.status = "FAILED"
            email_log.error_message = (
                "Gmail SMTP credentials are not configured (set EMAIL_HOST_USER and Google App Password)."
            )
            email_log.save(update_fields=["status", "error_message", "attempts"])
            return email_log
        if email_log.recipient_email.lower().endswith("@example.com"):
            email_log.status = "FAILED"
            email_log.error_message = (
                "Fictional @example.com address cannot receive real email. Edit student email first."
            )
            email_log.save(update_fields=["status", "error_message", "attempts"])
            return email_log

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
            logger.info("Email [%s] sent to %s", email_log.notification_type, email_log.recipient_email)
        else:
            email_log.status = "FAILED"
            email_log.error_message = "Email backend returned 0 messages sent."
            email_log.save(update_fields=["status", "error_message", "attempts"])
    except Exception as exc:
        email_log.status = "FAILED"
        email_log.error_message = str(exc)
        email_log.save(update_fields=["status", "error_message", "attempts"])
        logger.warning("Failed sending email [%s] to %s: %s", email_log.notification_type, email_log.recipient_email, exc)
    return email_log


def send_attendance_notification(attendance: Attendance) -> EmailLog | None:
    if attendance.email_sent:
        return None
    if EmailLog.objects.filter(attendance=attendance, status="SENT").exists():
        Attendance.objects.filter(pk=attendance.pk).update(email_sent=True)
        return None

    subject, body = build_attendance_email_content(attendance)
    email_log = EmailLog.objects.create(
        attendance=attendance,
        student=attendance.student,
        notification_type="PRESENT",
        target_date=attendance.date,
        recipient_email=attendance.student.email,
        subject=subject,
        body=body,
        status="PENDING",
    )
    return _dispatch_email_log(email_log)


def send_absent_email_notification(student: Student, target_date: date | None = None) -> EmailLog:
    day = target_date or timezone.localdate()
    subject, body = build_absent_email_content(student, day)
    email_log = EmailLog.objects.create(
        attendance=None,
        student=student,
        notification_type="ABSENT",
        target_date=day,
        recipient_email=student.email,
        subject=subject,
        body=body,
        status="PENDING",
    )
    return _dispatch_email_log(email_log)


def send_bus_event_email_notification(
    attendance: Attendance,
    event_type: str,
    event_time=None,
) -> EmailLog:
    notif_type = "BUS_LOGOUT" if event_type == "LOGOUT" else "BUS_LOGIN"
    subject, body = build_bus_event_email_content(attendance, event_type, event_time=event_time)
    email_log = EmailLog.objects.create(
        attendance=attendance,
        student=attendance.student,
        notification_type=notif_type,
        target_date=attendance.date,
        recipient_email=attendance.student.email,
        subject=subject,
        body=body,
        status="PENDING",
    )
    return _dispatch_email_log(email_log)


def send_test_email(recipient_email: str) -> tuple[bool, str]:
    if is_using_smtp_backend() and not is_smtp_configured():
        return False, "Gmail SMTP credentials are not configured in .env / environment variables."
    try:
        sent = send_mail(
            subject="AI School Bus Students Monitoring System - SMTP Test Email",
            message="Your Gmail SMTP notification configuration is working properly.",
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[recipient_email],
            fail_silently=False,
        )
        return (sent > 0), ("Test email sent successfully." if sent > 0 else "SMTP returned 0 sent.")
    except Exception as exc:
        return False, str(exc)


def retry_email_log(email_log: EmailLog) -> EmailLog:
    if email_log.status == "SENT":
        return email_log
    return _dispatch_email_log(email_log)
