from django.contrib.auth import views as auth_views
from django.urls import path
from attendance import views

urlpatterns = [
    path("manifest.webmanifest", views.pwa_manifest, name="pwa_manifest"),
    path("sw.js", views.pwa_service_worker, name="pwa_sw"),
    path("login/", auth_views.LoginView.as_view(template_name="attendance/login.html"), name="login"),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("", views.dashboard, name="dashboard"),
    path("students/", views.student_list, name="student_list"),
    path("register/", views.register_student, name="register_student"),
    path("students/<int:pk>/edit/", views.edit_student, name="edit_student"),
    path("students/<int:pk>/samples/", views.student_samples, name="student_samples"),
    path("students/<int:pk>/samples/<int:sample_id>/delete/", views.delete_face_sample, name="delete_face_sample"),
    path("students/<int:pk>/delete-biometrics/", views.delete_student_biometrics, name="delete_student_biometrics"),
    path("students/<int:pk>/toggle-active/", views.toggle_student_active, name="toggle_student_active"),
    path("students/<int:pk>/delete/", views.delete_student, name="delete_student"),
    path("dataset/enroll/", views.dataset_enrollment, name="dataset_enrollment"),
    path("dataset/reports/", views.dataset_report, name="dataset_report"),
    path("dataset/reports/<int:run_id>/csv/", views.dataset_report_csv, name="dataset_report_csv"),
    path("camera/", views.camera_page, name="camera"),
    path("video_feed/", views.video_feed, name="video_feed"),
    path("camera/status/", views.camera_status, name="camera_status"),
    path("api/recognize-frame/", views.recognize_frame_api, name="recognize_frame_api"),
    path("attendance/", views.attendance_list, name="attendance_list"),
    path("reports/", views.attendance_reports, name="attendance_reports"),
    path("reports/export/", views.attendance_report_csv, name="attendance_report_csv"),
    path("emails/", views.email_logs, name="email_logs"),
    path("emails/<int:pk>/retry/", views.retry_email_view, name="retry_email"),
    path("settings/", views.system_settings_view, name="system_settings"),
]
