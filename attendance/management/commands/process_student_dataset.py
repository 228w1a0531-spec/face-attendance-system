from django.core.management.base import BaseCommand, CommandError
from attendance.services.dataset_processor import DatasetProcessor


class Command(BaseCommand):
    help = "Process all student dataset folders, validate faces with YuNet, extract SFace embeddings, and generate report."

    def add_arguments(self, parser):
        parser.add_argument(
            "--dataset-dir",
            type=str,
            default=None,
            help="Override dataset directory path.",
        )
        parser.add_argument(
            "--no-resume",
            action="store_true",
            help="Start a fresh processing run instead of resuming an interrupted run.",
        )
        parser.add_argument(
            "--force",
            action="store_true",
            help="Reprocess all images and regenerate FaceSample embeddings even if hashes match.",
        )
        parser.add_argument(
            "--csv-out",
            type=str,
            default=None,
            help="Optional custom output path for the generated CSV report.",
        )

    def handle(self, *args, **options):
        processor = DatasetProcessor(dataset_dir=options["dataset_dir"])
        try:
            run = processor.process(
                resume=not options["no_resume"],
                force=options["force"],
                csv_out=options["csv_out"],
            )
        except Exception as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(self.style.SUCCESS(f"Dataset processing run #{run.pk} {run.status}"))
        self.stdout.write(f"Dataset Path             : {run.dataset_path}")
        self.stdout.write(f"Total Student Folders    : {run.total_folders}")
        self.stdout.write(f"Total Images Discovered  : {run.total_images_discovered}")
        self.stdout.write(f"Total Valid Images       : {run.total_valid_images}")
        self.stdout.write(f"Total Rejected Images    : {run.total_rejected_images}")
        self.stdout.write(f"Total Faces Detected     : {run.total_faces_detected}")
        self.stdout.write(f"Student Embeddings Ready : {run.total_embeddings_generated}")
        self.stdout.write(f"Duration (seconds)       : {run.duration_seconds:.2f}")
        self.stdout.write(f"CSV Report               : {run.report_csv_path}")

        rejected = list(run.image_results.filter(status="REJECTED"))
        if rejected:
            self.stdout.write(self.style.WARNING("\nRejected Images:"))
            for item in rejected:
                self.stdout.write(f"  - {item.folder_name}/{item.filename}: {item.rejection_reason}")
