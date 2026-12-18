from dataclasses import dataclass
from datetime import datetime
import logging
import math
from django.conf import settings
from django.db import IntegrityError, transaction
from django.utils import timezone
from attendance.models import Attendance, BusTripEvent, Student, SystemSettings
from attendance.services.email_service import (
    send_attendance_notification,
    send_bus_event_email_notification,
)
from attendance.services.sms_service import (
    send_attendance_sms_notification,
    send_bus_event_sms_notification,
)

logger = logging.getLogger("attendance")


@dataclass
class BusScanOutcome:
    attendance: Attendance
    created: bool
    bus_event: str  # "LOGIN", "LOGOUT", "COOLDOWN"
    current_bus_status: str  # "LOGIN", "LOGOUT"
    wait_seconds: int = 0
    trip_count: int = 1
    event_time: datetime | None = None


def mark_attendance(student: Student, confidence: float | None = None) -> tuple[Attendance, bool]:
    """Create at most one attendance record per student per calendar day and trigger initial login email + SMS."""
    today = timezone.localdate()
    now_ts = timezone.now()
    try:
        with transaction.atomic():
            defaults = {
                "status": "PRESENT",
                "bus_status": "LOGIN",
                "login_at": now_ts,
                "trip_count": 1,
            }
            if confidence is not None:
                defaults["confidence"] = round(float(confidence), 4)
            record, created = Attendance.objects.get_or_create(
                student=student,
                date=today,
                defaults=defaults,
            )
            if created:
                BusTripEvent.objects.create(
                    attendance=record,
                    student=student,
                    event_type="LOGIN",
                    event_date=today,
                    occurred_at=now_ts,
                    confidence=round(float(confidence), 4) if confidence is not None else None,
                )
    except IntegrityError:
        record = Attendance.objects.get(student=student, date=today)
        created = False

    if created:
        logger.info(
            "Marked bus LOGIN attendance for %s (%s) on %s (confidence=%s)",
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


def record_bus_attendance(
    student: Student,
    confidence: float | None = None,
    *,
    now: datetime | None = None,
) -> BusScanOutcome:
    """
    Toggle School Bus LOGIN (boarding) and LOGOUT (alighting) for a student.
    Enforces SystemSettings.bus_scan_gap_seconds (default 120s / 2 minutes)
    between consecutive transitions (LOGIN -> LOGOUT and LOGOUT -> LOGIN).
    """
    now_ts = now or timezone.now()
    today = timezone.localdate(now_ts)
    cfg = SystemSettings.get_solo()
    gap_seconds = max(0, int(cfg.bus_scan_gap_seconds))
    rounded_conf = round(float(confidence), 4) if confidence is not None else None

    with transaction.atomic():
        record = Attendance.objects.filter(student=student, date=today).first()
        if record is None:
            record = Attendance.objects.create(
                student=student,
                date=today,
                status="PRESENT",
                bus_status="LOGIN",
                login_at=now_ts,
                trip_count=1,
                confidence=rounded_conf,
            )
            BusTripEvent.objects.create(
                attendance=record,
                student=student,
                event_type="LOGIN",
                event_date=today,
                occurred_at=now_ts,
                confidence=rounded_conf,
            )
            event_created = "LOGIN"
        else:
            last_event = (
                BusTripEvent.objects.filter(student=student, event_date=today)
                .order_by("-occurred_at", "-id")
                .first()
            )
            last_type = last_event.event_type if last_event else (record.bus_status or "LOGIN")
            last_time = last_event.occurred_at if last_event else (record.logout_at or record.login_at or record.marked_at)
            elapsed = (now_ts - last_time).total_seconds()

            if elapsed < gap_seconds:
                wait_left = max(1, int(math.ceil(gap_seconds - elapsed)))
                return BusScanOutcome(
                    attendance=record,
                    created=False,
                    bus_event="COOLDOWN",
                    current_bus_status=last_type,
                    wait_seconds=wait_left,
                    trip_count=record.trip_count,
                    event_time=last_time,
                )

            next_type = "LOGOUT" if last_type == "LOGIN" else "LOGIN"
            BusTripEvent.objects.create(
                attendance=record,
                student=student,
                event_type=next_type,
                event_date=today,
                occurred_at=now_ts,
                confidence=rounded_conf,
            )
            if next_type == "LOGOUT":
                record.bus_status = "LOGOUT"
                record.logout_at = now_ts
                record.save(update_fields=["bus_status", "logout_at"])
            else:
                record.bus_status = "LOGIN"
                record.login_at = now_ts
                record.trip_count = record.trip_count + 1
                record.save(update_fields=["bus_status", "login_at", "trip_count"])
            event_created = next_type

    if event_created == "LOGIN" and record.trip_count == 1:
        logger.info(
            "Marked bus LOGIN attendance for %s (%s) on %s (confidence=%s)",
            student.full_name,
            student.student_id,
            today,
            confidence,
        )
        send_attendance_notification(record)
        if getattr(settings, "SMS_AUTO_SEND_ON_PRESENT", True) and student.phone_number:
            send_attendance_sms_notification(record)
    else:
        logger.info(
            "Recorded bus %s for %s (%s) on %s (trip=%s)",
            event_created,
            student.full_name,
            student.student_id,
            today,
            record.trip_count,
        )
        send_bus_event_email_notification(record, event_created, event_time=now_ts)
        if getattr(settings, "SMS_AUTO_SEND_ON_PRESENT", True) and student.phone_number:
            send_bus_event_sms_notification(record, event_created, event_time=now_ts)

    record.refresh_from_db()
    return BusScanOutcome(
        attendance=record,
        created=True,
        bus_event=event_created,
        current_bus_status=record.bus_status,
        wait_seconds=0,
        trip_count=record.trip_count,
        event_time=now_ts,
    )
