from pathlib import Path
from django import forms
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.password_validation import validate_password
from .models import Student, SystemSettings
from .services.sms_service import normalize_phone_number


class MultipleFileInput(forms.ClearableFileInput):
    allow_multiple_selected = True


class MultipleFileField(forms.FileField):
    widget = MultipleFileInput

    def clean(self, data, initial=None):
        if not data:
            return []
        files = data if isinstance(data, (list, tuple)) else [data]
        return [super(MultipleFileField, self).clean(item, initial) for item in files]


def _validate_uploaded_face_files(files, *, min_required: int, max_allowed: int = 15):
    if len(files) < min_required or len(files) > max_allowed:
        raise forms.ValidationError(f"Provide between {min_required} and {max_allowed} images.")
    allowed_exts = tuple(ext.lower() for ext in settings.SUPPORTED_IMAGE_EXTENSIONS)
    for f in files:
        if f.size > 10 * 1024 * 1024:
            raise forms.ValidationError("Each image must be 10 MB or smaller.")
        suffix = Path(f.name).suffix.lower()
        if suffix not in allowed_exts:
            raise forms.ValidationError(
                f"Unsupported format '{f.name}'. Allowed: {', '.join(allowed_exts)}"
            )
    return files


class StudentRegistrationForm(forms.ModelForm):
    face_images = MultipleFileField(
        widget=MultipleFileInput(
            attrs={
                "multiple": True,
                "accept": ".jpg,.jpeg,.png,.bmp,.webp,image/jpeg,image/png,image/bmp,image/webp",
                "class": "form-control",
            }
        ),
        required=True,
        help_text="Upload or capture clear face images (JPG, JPEG, PNG, BMP, WEBP). One face per image.",
    )

    class Meta:
        model = Student
        fields = ["student_id", "full_name", "email", "phone_number"]
        widgets = {
            "student_id": forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. 2015"}),
            "full_name": forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. Karthik Reddy"}),
            "email": forms.EmailInput(attrs={"class": "form-control", "placeholder": "student@gmail.com"}),
            "phone_number": forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. 9876543210 or +919876543210"}),
        }

    def clean_phone_number(self):
        raw = self.cleaned_data.get("phone_number", "")
        if not raw.strip():
            return ""
        try:
            return normalize_phone_number(raw)
        except ValueError as exc:
            raise forms.ValidationError(str(exc))

    def clean_face_images(self):
        files = self.files.getlist("face_images")
        cfg = SystemSettings.get_solo()
        min_required = max(1, int(cfg.min_valid_samples_per_student))
        return _validate_uploaded_face_files(files, min_required=min_required)


class StudentEditForm(forms.ModelForm):
    class Meta:
        model = Student
        fields = ["student_id", "full_name", "email", "phone_number", "is_active"]
        widgets = {
            "student_id": forms.TextInput(attrs={"class": "form-control"}),
            "full_name": forms.TextInput(attrs={"class": "form-control"}),
            "email": forms.EmailInput(attrs={"class": "form-control"}),
            "phone_number": forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. +919876543210"}),
            "is_active": forms.CheckboxInput(attrs={"class": "form-check-input"}),
        }

    def clean_phone_number(self):
        raw = self.cleaned_data.get("phone_number", "")
        if not raw.strip():
            return ""
        try:
            return normalize_phone_number(raw)
        except ValueError as exc:
            raise forms.ValidationError(str(exc))


class AddFaceSamplesForm(forms.Form):
    face_images = MultipleFileField(
        widget=MultipleFileInput(
            attrs={
                "multiple": True,
                "accept": ".jpg,.jpeg,.png,.bmp,.webp,image/jpeg,image/png,image/bmp,image/webp",
                "class": "form-control",
            }
        ),
        required=True,
        help_text="Upload or capture 1–15 additional clear face images.",
    )

    def clean_face_images(self):
        files = self.files.getlist("face_images")
        return _validate_uploaded_face_files(files, min_required=1)


class SystemSettingsForm(forms.ModelForm):
    class Meta:
        model = SystemSettings
        fields = [
            "face_match_threshold",
            "temporal_consistency_frames",
            "recognition_cooldown_seconds",
            "bus_scan_gap_seconds",
            "min_image_side",
            "min_face_size",
            "min_blur_score",
            "min_brightness",
            "max_brightness",
            "min_valid_samples_per_student",
            "dataset_dir",
            "camera_index",
        ]
        widgets = {
            field: forms.NumberInput(attrs={"class": "form-control", "step": "any"})
            if field in {"face_match_threshold", "min_blur_score", "min_brightness", "max_brightness"}
            else (
                forms.TextInput(attrs={"class": "form-control"})
                if field == "dataset_dir"
                else forms.NumberInput(attrs={"class": "form-control"})
            )
            for field in fields
        }

    def clean(self):
        cleaned = super().clean()
        min_b = cleaned.get("min_brightness")
        max_b = cleaned.get("max_brightness")
        if min_b is not None and max_b is not None and min_b >= max_b:
            self.add_error("max_brightness", "Max brightness must be greater than min brightness.")
        thresh = cleaned.get("face_match_threshold")
        if thresh is not None and not (0.05 <= thresh <= 0.99):
            self.add_error("face_match_threshold", "Threshold must be between 0.05 and 0.99.")
        return cleaned


class TeacherRegistrationForm(forms.Form):
    username = forms.CharField(
        max_length=150,
        widget=forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. teacher_anitha"}),
    )
    first_name = forms.CharField(
        label="Teacher / Monitor Full Name",
        max_length=150,
        widget=forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. Anitha Sharma"}),
    )
    email = forms.EmailField(
        widget=forms.EmailInput(attrs={"class": "form-control", "placeholder": "teacher@school.edu"}),
    )
    password = forms.CharField(
        widget=forms.PasswordInput(attrs={"class": "form-control"}),
    )
    confirm_password = forms.CharField(
        widget=forms.PasswordInput(attrs={"class": "form-control"}),
    )

    def clean_username(self):
        uname = self.cleaned_data["username"].strip()
        User = get_user_model()
        if User.objects.filter(username__iexact=uname).exists():
            raise forms.ValidationError("This username is already taken.")
        return uname

    def clean(self):
        cleaned = super().clean()
        p1 = cleaned.get("password")
        p2 = cleaned.get("confirm_password")
        if p1 and p2 and p1 != p2:
            self.add_error("confirm_password", "Passwords do not match.")
        if p1:
            validate_password(p1)
        return cleaned


class AdminRegistrationForm(TeacherRegistrationForm):
    first_name = forms.CharField(
        label="Admin Full Name",
        max_length=150,
        widget=forms.TextInput(attrs={"class": "form-control", "placeholder": "e.g. Transport Admin"}),
    )
    admin_code = forms.CharField(
        label="Admin Authorization Code",
        required=False,
        widget=forms.PasswordInput(attrs={"class": "form-control", "placeholder": "Required unless logged in as Admin"}),
    )
