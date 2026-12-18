from django.conf import settings
from django.db import models


class Student(models.Model):
    student_id = models.CharField(max_length=30, unique=True)
    full_name = models.CharField(max_length=150)
    email = models.EmailField(unique=True)
    phone_number = models.CharField(max_length=20, blank=True, default="")
    folder_name = models.CharField(max_length=100, blank=True, default="")
    embedding = models.JSONField(null=True, blank=True)
    valid_sample_count = models.PositiveIntegerField(default=0)
    is_active = models.BooleanField(default=True)
    updated_at = models.DateTimeField(auto_now=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["student_id"]

    def __str__(self):
        return f"{self.full_name} ({self.student_id})"

    @property
    def is_placeholder_email(self) -> bool:
        return self.email.lower().endswith("@example.com")

    @property
    def has_embedding(self) -> bool:
        return bool(self.embedding)


class FaceSample(models.Model):
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name="face_samples")
    image = models.ImageField(upload_to="face_samples/%Y/%m/", blank=True)
    thumbnail_data = models.TextField(blank=True, default="")
    source_path = models.CharField(max_length=500, blank=True, default="")
    source_filename = models.CharField(max_length=255, blank=True, default="")
    file_hash = models.CharField(max_length=64, blank=True, default="", db_index=True)
    embedding = models.JSONField(null=True, blank=True)
    detection_confidence = models.FloatField(default=0.0)
    blur_score = models.FloatField()
    brightness = models.FloatField()
    face_width = models.PositiveIntegerField()
    face_height = models.PositiveIntegerField()
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        label = self.source_filename or f"{self.created_at:%Y-%m-%d}"
        return f"Face sample for {self.student.student_id} ({label})"


class Attendance(models.Model):
    STATUS_CHOICES = [("PRESENT", "Present")]
    BUS_STATUS_CHOICES = [
        ("LOGIN", "Logged In (On Bus)"),
        ("LOGOUT", "Logged Out (Dropped Off)"),
    ]
    student = models.ForeignKey(Student, on_delete=models.PROTECT, related_name="attendance_records")
    date = models.DateField(db_index=True)
    marked_at = models.DateTimeField(auto_now_add=True)
    login_at = models.DateTimeField(null=True, blank=True)
    logout_at = models.DateTimeField(null=True, blank=True)
    bus_status = models.CharField(max_length=15, choices=BUS_STATUS_CHOICES, default="LOGIN")
    trip_count = models.PositiveIntegerField(default=1)
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default="PRESENT")
    confidence = models.FloatField(null=True, blank=True)
    email_sent = models.BooleanField(default=False)
    sms_sent = models.BooleanField(default=False)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["student", "date"], name="unique_student_attendance_per_day")
        ]
        ordering = ["-marked_at"]

    def __str__(self):
        return f"{self.student.student_id} - {self.date} - {self.status} ({self.bus_status})"


class BusTripEvent(models.Model):
    EVENT_CHOICES = [
        ("LOGIN", "Bus Login (Boarded)"),
        ("LOGOUT", "Bus Logout (Dropped Off)"),
    ]
    attendance = models.ForeignKey(Attendance, on_delete=models.CASCADE, related_name="bus_events")
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name="bus_events")
    event_type = models.CharField(max_length=10, choices=EVENT_CHOICES)
    event_date = models.DateField(db_index=True)
    occurred_at = models.DateTimeField(db_index=True)
    confidence = models.FloatField(null=True, blank=True)

    class Meta:
        ordering = ["-occurred_at", "-id"]

    def __str__(self):
        return f"{self.student.student_id} - {self.event_type} @ {self.occurred_at:%Y-%m-%d %H:%M:%S}"


class EmailLog(models.Model):
    STATUS_CHOICES = [
        ("PENDING", "Pending"),
        ("SENT", "Sent"),
        ("FAILED", "Failed"),
    ]
    TYPE_CHOICES = [
        ("PRESENT", "Present"),
        ("ABSENT", "Absent"),
        ("BUS_LOGIN", "Bus Login"),
        ("BUS_LOGOUT", "Bus Logout"),
        ("TEST", "Test"),
    ]
    attendance = models.ForeignKey(
        Attendance,
        on_delete=models.CASCADE,
        related_name="email_logs",
        null=True,
        blank=True,
    )
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name="email_logs")
    notification_type = models.CharField(max_length=15, choices=TYPE_CHOICES, default="PRESENT")
    target_date = models.DateField(null=True, blank=True, db_index=True)
    recipient_email = models.EmailField()
    subject = models.CharField(max_length=255)
    body = models.TextField()
    status = models.CharField(max_length=15, choices=STATUS_CHOICES, default="PENDING")
    error_message = models.TextField(blank=True, default="")
    attempts = models.PositiveIntegerField(default=0)
    sent_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.recipient_email} [{self.notification_type}] - {self.status}"


class SmsLog(models.Model):
    STATUS_CHOICES = [
        ("PENDING", "Pending"),
        ("SENT", "Sent"),
        ("SIMULATED", "Simulated (Console)"),
        ("FAILED", "Failed"),
    ]
    TYPE_CHOICES = [
        ("PRESENT", "Present"),
        ("ABSENT", "Absent"),
        ("BUS_LOGIN", "Bus Login"),
        ("BUS_LOGOUT", "Bus Logout"),
        ("TEST", "Test"),
    ]
    attendance = models.ForeignKey(
        Attendance,
        on_delete=models.CASCADE,
        related_name="sms_logs",
        null=True,
        blank=True,
    )
    student = models.ForeignKey(Student, on_delete=models.CASCADE, related_name="sms_logs")
    notification_type = models.CharField(max_length=15, choices=TYPE_CHOICES, default="PRESENT")
    target_date = models.DateField(null=True, blank=True, db_index=True)
    phone_number = models.CharField(max_length=20)
    message = models.TextField()
    provider = models.CharField(max_length=20, default="console")
    status = models.CharField(max_length=15, choices=STATUS_CHOICES, default="PENDING")
    provider_message_id = models.CharField(max_length=120, blank=True, default="")
    error_message = models.TextField(blank=True, default="")
    attempts = models.PositiveIntegerField(default=0)
    sent_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"{self.phone_number} [{self.notification_type}] - {self.status}"


class UnknownDetectionLog(models.Model):
    detected_at = models.DateTimeField(auto_now_add=True, db_index=True)
    best_candidate = models.ForeignKey(
        Student,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="near_unknown_detections",
    )
    best_similarity = models.FloatField(default=0.0)
    threshold_used = models.FloatField(default=0.40)
    camera_index = models.IntegerField(default=0)

    class Meta:
        ordering = ["-detected_at"]

    def __str__(self):
        return f"Unknown face @ {self.detected_at:%Y-%m-%d %H:%M:%S} (best={self.best_similarity:.3f})"


class DatasetProcessingRun(models.Model):
    STATUS_CHOICES = [
        ("RUNNING", "Running"),
        ("COMPLETED", "Completed"),
        ("FAILED", "Failed"),
        ("INTERRUPTED", "Interrupted"),
    ]
    dataset_path = models.CharField(max_length=500)
    status = models.CharField(max_length=20, choices=STATUS_CHOICES, default="RUNNING")
    total_folders = models.PositiveIntegerField(default=0)
    total_images_discovered = models.PositiveIntegerField(default=0)
    total_valid_images = models.PositiveIntegerField(default=0)
    total_rejected_images = models.PositiveIntegerField(default=0)
    total_faces_detected = models.PositiveIntegerField(default=0)
    total_embeddings_generated = models.PositiveIntegerField(default=0)
    duration_seconds = models.FloatField(default=0.0)
    report_csv_path = models.CharField(max_length=500, blank=True, default="")
    student_summary = models.JSONField(default=dict, blank=True)
    notes = models.TextField(blank=True, default="")
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]

    def __str__(self):
        return f"Dataset Run #{self.pk} ({self.status})"


class DatasetImageResult(models.Model):
    STATUS_CHOICES = [
        ("VALID", "Valid"),
        ("REJECTED", "Rejected"),
    ]
    run = models.ForeignKey(DatasetProcessingRun, on_delete=models.CASCADE, related_name="image_results")
    student = models.ForeignKey(
        Student,
        on_delete=models.SET_NULL,
        null=True,
        blank=True,
        related_name="dataset_results",
    )
    folder_name = models.CharField(max_length=100)
    filename = models.CharField(max_length=255)
    file_path = models.CharField(max_length=500)
    file_hash = models.CharField(max_length=64, blank=True, default="")
    status = models.CharField(max_length=15, choices=STATUS_CHOICES)
    rejection_reason = models.CharField(max_length=255, blank=True, default="")
    faces_detected = models.PositiveIntegerField(default=0)
    blur_score = models.FloatField(null=True, blank=True)
    brightness = models.FloatField(null=True, blank=True)
    face_width = models.PositiveIntegerField(null=True, blank=True)
    face_height = models.PositiveIntegerField(null=True, blank=True)
    processed_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        constraints = [
            models.UniqueConstraint(fields=["run", "file_path"], name="unique_file_per_processing_run")
        ]
        ordering = ["folder_name", "filename"]

    def __str__(self):
        return f"{self.folder_name}/{self.filename} -> {self.status}"


class SystemSettings(models.Model):
    face_match_threshold = models.FloatField(default=settings.FACE_MATCH_THRESHOLD)
    calibrated_at = models.DateTimeField(null=True, blank=True)
    calibration_summary = models.JSONField(default=dict, blank=True)
    temporal_consistency_frames = models.PositiveIntegerField(default=settings.TEMPORAL_CONSISTENCY_FRAMES)
    recognition_cooldown_seconds = models.PositiveIntegerField(default=settings.RECOGNITION_COOLDOWN_SECONDS)
    bus_scan_gap_seconds = models.PositiveIntegerField(default=settings.BUS_SCAN_GAP_SECONDS)
    min_image_side = models.PositiveIntegerField(default=settings.MIN_IMAGE_SIDE)
    min_face_size = models.PositiveIntegerField(default=settings.MIN_FACE_SIZE)
    min_blur_score = models.FloatField(default=settings.MIN_BLUR_SCORE)
    min_brightness = models.FloatField(default=settings.MIN_BRIGHTNESS)
    max_brightness = models.FloatField(default=settings.MAX_BRIGHTNESS)
    min_valid_samples_per_student = models.PositiveIntegerField(default=settings.MIN_VALID_SAMPLES_PER_STUDENT)
    dataset_dir = models.CharField(max_length=500, default=str(settings.DATASET_DIR))
    camera_index = models.IntegerField(default=settings.CAMERA_INDEX)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        verbose_name = "System Settings"
        verbose_name_plural = "System Settings"

    @classmethod
    def get_solo(cls) -> "SystemSettings":
        obj, _ = cls.objects.get_or_create(
            pk=1,
            defaults={
                "face_match_threshold": settings.FACE_MATCH_THRESHOLD,
                "temporal_consistency_frames": settings.TEMPORAL_CONSISTENCY_FRAMES,
                "recognition_cooldown_seconds": settings.RECOGNITION_COOLDOWN_SECONDS,
                "bus_scan_gap_seconds": settings.BUS_SCAN_GAP_SECONDS,
                "min_image_side": settings.MIN_IMAGE_SIDE,
                "min_face_size": settings.MIN_FACE_SIZE,
                "min_blur_score": settings.MIN_BLUR_SCORE,
                "min_brightness": settings.MIN_BRIGHTNESS,
                "max_brightness": settings.MAX_BRIGHTNESS,
                "min_valid_samples_per_student": settings.MIN_VALID_SAMPLES_PER_STUDENT,
                "dataset_dir": str(settings.DATASET_DIR),
                "camera_index": settings.CAMERA_INDEX,
            },
        )
        return obj
