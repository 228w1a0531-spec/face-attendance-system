import base64
from datetime import date
import json
import logging
import re
import urllib.error
import urllib.parse
import urllib.request
from django.conf import settings
from django.utils import timezone
from attendance.models import Attendance, SmsLog, Student

logger = logging.getLogger("attendance")


def normalize_phone_number(raw_phone: str) -> str:
    """Normalize local 10-digit or E.164 phone numbers cleanly."""
    cleaned = re.sub(r"[\s\-()]+", "", (raw_phone or "").strip())
    if not cleaned:
        return ""
    if cleaned.startswith("+"):
        digits = cleaned[1:]
        if not digits.isdigit() or not (10 <= len(digits) <= 15):
            raise ValueError("Phone number must contain 10 to 15 digits.")
        return "+" + digits
    if not cleaned.isdigit():
        raise ValueError("Phone number must contain only digits (or start with + country code).")
    if len(cleaned) == 10:
        prefix = settings.DEFAULT_COUNTRY_CODE or "+91"
        if not prefix.startswith("+"):
            prefix = "+" + prefix
        return prefix + cleaned
    if 11 <= len(cleaned) <= 15:
        return "+" + cleaned
    raise ValueError("Phone number must be 10 digits or a valid international number.")


def is_sms_provider_configured(provider: str | None = None) -> bool:
    prov = (provider or settings.SMS_PROVIDER or "console").lower()
    if prov == "twilio":
        return bool(settings.TWILIO_ACCOUNT_SID and settings.TWILIO_AUTH_TOKEN and settings.TWILIO_FROM_NUMBER)
    if prov == "fast2sms":
        return bool(settings.FAST2SMS_API_KEY)
    return True


def build_present_sms_message(attendance: Attendance) -> str:
    student = attendance.student
    local_dt = timezone.localtime(attendance.marked_at)
    return (
        f"AI School Bus: {student.full_name} (ID {student.student_id}) LOGIN / PRESENT on "
        f"{attendance.date.strftime('%d-%m-%Y')} at {local_dt.strftime('%I:%M %p')}."
    )


def build_absent_sms_message(student: Student, target_date: date) -> str:
    return (
        f"AI School Bus Alert: {student.full_name} (ID {student.student_id}) is marked ABSENT on "
        f"{target_date.strftime('%d-%m-%Y')}. Contact teacher/admin if this is an error."
    )


def build_bus_event_sms_message(attendance: Attendance, event_type: str, event_time=None) -> str:
    student = attendance.student
    local_dt = timezone.localtime(event_time or timezone.now())
    if event_type == "LOGOUT":
        return (
            f"AI School Bus LOGOUT: {student.full_name} (ID {student.student_id}) dropped off on "
            f"{attendance.date.strftime('%d-%m-%Y')} at {local_dt.strftime('%I:%M %p')}."
        )
    return (
        f"AI School Bus LOGIN: {student.full_name} (ID {student.student_id}) boarded bus (Trip #{attendance.trip_count}) on "
        f"{attendance.date.strftime('%d-%m-%Y')} at {local_dt.strftime('%I:%M %p')}."
    )


def _send_via_twilio(phone_number: str, message: str) -> str:
    sid = settings.TWILIO_ACCOUNT_SID
    token = settings.TWILIO_AUTH_TOKEN
    from_num = settings.TWILIO_FROM_NUMBER
    if not (sid and token and from_num):
        raise ValueError("Twilio credentials (TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_FROM_NUMBER) not set.")

    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
    data = urllib.parse.urlencode({"To": phone_number, "From": from_num, "Body": message}).encode("utf-8")
    auth = base64.b64encode(f"{sid}:{token}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        url,
        data=data,
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        return str(payload.get("sid", ""))


def _send_via_fast2sms(phone_number: str, message: str) -> str:
    api_key = settings.FAST2SMS_API_KEY
    if not api_key:
        raise ValueError("FAST2SMS_API_KEY is not set.")
    digits = re.sub(r"\D", "", phone_number)
    if digits.startswith("91") and len(digits) == 12:
        digits = digits[2:]
    url = "https://www.fast2sms.com/dev/bulkV2"
    body = json.dumps({"route": "q", "message": message, "numbers": digits}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "authorization": api_key,
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
        if not payload.get("return"):
            raise RuntimeError(f"Fast2SMS error: {payload}")
        return str(payload.get("request_id", ""))


def _dispatch_sms_log(sms_log: SmsLog) -> SmsLog:
    sms_log.attempts += 1
    provider = (settings.SMS_PROVIDER or "console").lower()
    sms_log.provider = provider

    if not sms_log.phone_number:
        sms_log.status = "FAILED"
        sms_log.error_message = "Student does not have a registered mobile number."
        sms_log.save(update_fields=["provider", "status", "error_message", "attempts"])
        return sms_log

    try:
        normalized = normalize_phone_number(sms_log.phone_number)
        sms_log.phone_number = normalized
        if provider == "twilio":
            msg_id = _send_via_twilio(normalized, sms_log.message)
            sms_log.status = "SENT"
            sms_log.provider_message_id = msg_id
            sms_log.error_message = ""
            sms_log.sent_at = timezone.now()
        elif provider == "fast2sms":
            msg_id = _send_via_fast2sms(normalized, sms_log.message)
            sms_log.status = "SENT"
            sms_log.provider_message_id = msg_id
            sms_log.error_message = ""
            sms_log.sent_at = timezone.now()
        elif provider == "console":
            logger.info("[SMS-SIMULATED] To %s: %s", normalized, sms_log.message)
            sms_log.status = "SIMULATED"
            sms_log.error_message = (
                "Simulated locally (SMS_PROVIDER=console). Set SMS_PROVIDER=twilio or fast2sms for carrier SMS."
            )
            sms_log.sent_at = timezone.now()
        else:
            raise ValueError(f"Unsupported SMS_PROVIDER '{provider}'. Use console, twilio, or fast2sms.")

        sms_log.save(
            update_fields=[
                "phone_number",
                "provider",
                "status",
                "provider_message_id",
                "error_message",
                "attempts",
                "sent_at",
            ]
        )
        if sms_log.attendance_id and sms_log.status == "SENT":
            Attendance.objects.filter(pk=sms_log.attendance_id).update(sms_sent=True)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="ignore")
        sms_log.status = "FAILED"
        sms_log.error_message = f"HTTP {exc.code}: {err_body or exc.reason}"
        sms_log.save(update_fields=["provider", "status", "error_message", "attempts"])
        logger.warning("Failed sending SMS to %s: %s", sms_log.phone_number, sms_log.error_message)
    except Exception as exc:
        sms_log.status = "FAILED"
        sms_log.error_message = str(exc)
        sms_log.save(update_fields=["provider", "status", "error_message", "attempts"])
        logger.warning("Failed sending SMS to %s: %s", sms_log.phone_number, exc)
    return sms_log


def send_attendance_sms_notification(attendance: Attendance) -> SmsLog | None:
    student = attendance.student
    if not student.phone_number:
        return None
    if attendance.sms_sent or SmsLog.objects.filter(attendance=attendance, status="SENT").exists():
        return None

    message = build_present_sms_message(attendance)
    sms_log = SmsLog.objects.create(
        attendance=attendance,
        student=student,
        notification_type="PRESENT",
        target_date=attendance.date,
        phone_number=student.phone_number,
        message=message,
        provider=(settings.SMS_PROVIDER or "console").lower(),
        status="PENDING",
    )
    return _dispatch_sms_log(sms_log)


def send_absent_sms_notification(student: Student, target_date: date | None = None) -> SmsLog:
    day = target_date or timezone.localdate()
    message = build_absent_sms_message(student, day)
    sms_log = SmsLog.objects.create(
        attendance=None,
        student=student,
        notification_type="ABSENT",
        target_date=day,
        phone_number=student.phone_number or "",
        message=message,
        provider=(settings.SMS_PROVIDER or "console").lower(),
        status="PENDING",
    )
    return _dispatch_sms_log(sms_log)


def send_bus_event_sms_notification(
    attendance: Attendance,
    event_type: str,
    event_time=None,
) -> SmsLog | None:
    student = attendance.student
    if not student.phone_number:
        return None
    notif_type = "BUS_LOGOUT" if event_type == "LOGOUT" else "BUS_LOGIN"
    message = build_bus_event_sms_message(attendance, event_type, event_time=event_time)
    sms_log = SmsLog.objects.create(
        attendance=attendance,
        student=student,
        notification_type=notif_type,
        target_date=attendance.date,
        phone_number=student.phone_number,
        message=message,
        provider=(settings.SMS_PROVIDER or "console").lower(),
        status="PENDING",
    )
    return _dispatch_sms_log(sms_log)


def retry_sms_log(sms_log: SmsLog) -> SmsLog:
    if sms_log.status == "SENT":
        return sms_log
    return _dispatch_sms_log(sms_log)
