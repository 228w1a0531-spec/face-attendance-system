from django.core.management.base import BaseCommand, CommandError
from attendance.services.embedding_service import calibrate_similarity_threshold


class Command(BaseCommand):
    help = "Calibrate SFace cosine similarity threshold using enrolled FaceSample embeddings."

    def add_arguments(self, parser):
        parser.add_argument(
            "--save",
            action="store_true",
            help="Persist the recommended threshold into SystemSettings.",
        )

    def handle(self, *args, **options):
        try:
            summary = calibrate_similarity_threshold(save=options["save"])
        except Exception as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(self.style.SUCCESS("Recognition Threshold Calibration Results"))
        for key, value in summary.items():
            self.stdout.write(f"  {key}: {value}")
        if options["save"]:
            self.stdout.write(
                self.style.SUCCESS(
                    f"Saved recommended threshold {summary['recommended_threshold']} to SystemSettings."
                )
            )
        else:
            self.stdout.write("Run with --save to apply this threshold to live recognition.")
