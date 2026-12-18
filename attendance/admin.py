from django.contrib import admin
from .models import (
    Attendance,
    BusTripEvent,
    DatasetImageResult,
    DatasetProcessingRun,
    EmailLog,
    FaceSample,
    SmsLog,
    Student,
    SystemSettings,
    UnknownDetectionLog,
)


@admin.register(Student)
class StudentAdmin(admin.ModelAdmin):
    list_display = ("student_id", "full_name", "email", "phone_number", "folder_name", "valid_sample_count", "is_active", "created_at")
    search_fields = ("student_id", "full_name", "email", "phone_number", "folder_name")
    list_filter = ("is_active",)


@admin.register(FaceSample)
class FaceSampleAdmin(admin.ModelAdmin):
    list_display = ("student", "source_filename", "blur_score", "brightness", "face_width", "face_height", "created_at")
    search_fields = ("student__student_id", "student__full_name", "source_filename")


@admin.register(Attendance)
class AttendanceAdmin(admin.ModelAdmin):
    list_display = ("student", "date", "marked_at", "login_at", "logout_at", "bus_status", "trip_count", "status", "confidence", "email_sent")
    search_fields = ("student__student_id", "student__full_name")
    list_filter = ("date", "status", "bus_status", "email_sent")


@admin.register(BusTripEvent)
class BusTripEventAdmin(admin.ModelAdmin):
    list_display = ("student", "event_type", "event_date", "occurred_at", "confidence")
    search_fields = ("student__student_id", "student__full_name")
    list_filter = ("event_type", "event_date")


@admin.register(EmailLog)
class EmailLogAdmin(admin.ModelAdmin):
    list_display = ("student", "notification_type", "recipient_email", "status", "attempts", "sent_at", "created_at")
    search_fields = ("student__student_id", "student__full_name", "recipient_email")
    list_filter = ("status", "notification_type")


@admin.register(SmsLog)
class SmsLogAdmin(admin.ModelAdmin):
    list_display = ("student", "notification_type", "phone_number", "provider", "status", "attempts", "sent_at")
    search_fields = ("student__student_id", "student__full_name", "phone_number")
    list_filter = ("status", "provider", "notification_type")


@admin.register(UnknownDetectionLog)
class UnknownDetectionLogAdmin(admin.ModelAdmin):
    list_display = ("detected_at", "best_candidate", "best_similarity", "threshold_used", "camera_index")
    list_filter = ("camera_index",)


@admin.register(DatasetProcessingRun)
class DatasetProcessingRunAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "status",
        "total_folders",
        "total_images_discovered",
        "total_valid_images",
        "total_rejected_images",
        "total_embeddings_generated",
        "duration_seconds",
        "started_at",
    )
    list_filter = ("status",)


@admin.register(DatasetImageResult)
class DatasetImageResultAdmin(admin.ModelAdmin):
    list_display = ("run", "folder_name", "filename", "status", "faces_detected", "rejection_reason")
    search_fields = ("folder_name", "filename", "rejection_reason")
    list_filter = ("status", "folder_name")


@admin.register(SystemSettings)
class SystemSettingsAdmin(admin.ModelAdmin):
    list_display = ("face_match_threshold", "temporal_consistency_frames", "min_face_size", "min_blur_score", "updated_at")
