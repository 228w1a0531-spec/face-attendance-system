from pathlib import Path
import urllib.request
from django.conf import settings
from django.core.management.base import BaseCommand, CommandError
from attendance.services.face_detection import get_face_detector, reset_face_detector
from attendance.services.face_recognition import get_face_recognizer, reset_face_recognizer

MODEL_SOURCES = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}


class Command(BaseCommand):
    help = "Download official OpenCV Zoo YuNet & SFace ONNX models and verify they load."

    def add_arguments(self, parser):
        parser.add_argument(
            "--force",
            action="store_true",
            help="Re-download model files even if they already exist locally.",
        )

    def handle(self, *args, **options):
        models_dir = Path(settings.MODELS_DIR)
        models_dir.mkdir(parents=True, exist_ok=True)
        targets = {
            "face_detection_yunet_2023mar.onnx": Path(settings.FACE_DETECTOR_MODEL),
            "face_recognition_sface_2021dec.onnx": Path(settings.FACE_RECOGNIZER_MODEL),
        }

        for filename, target_path in targets.items():
            if target_path.exists() and target_path.stat().st_size > 0 and not options["force"]:
                self.stdout.write(self.style.SUCCESS(f"Found existing model: {target_path}"))
                continue
            url = MODEL_SOURCES[filename]
            self.stdout.write(f"Downloading {filename} from {url} ...")
            try:
                urllib.request.urlretrieve(url, target_path)
            except Exception as exc:
                raise CommandError(f"Failed to download {filename}: {exc}") from exc
            if not target_path.exists() or target_path.stat().st_size == 0:
                raise CommandError(f"Downloaded file is empty: {target_path}")
            self.stdout.write(
                self.style.SUCCESS(f"Downloaded {filename} ({target_path.stat().st_size:,} bytes)")
            )

        reset_face_detector()
        reset_face_recognizer()
        try:
            get_face_detector()
            get_face_recognizer()
        except Exception as exc:
            raise CommandError(f"Model verification failed: {exc}") from exc

        self.stdout.write(self.style.SUCCESS("Verified both YuNet and SFace models load successfully."))
