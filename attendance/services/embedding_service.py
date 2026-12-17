import logging
from typing import Iterable
import numpy as np
from django.utils import timezone
from attendance.models import FaceSample, Student, SystemSettings

logger = logging.getLogger("attendance")


def aggregate_embeddings(vectors: Iterable[list[float] | np.ndarray]) -> list[float]:
    """Compute an L2-normalized mean embedding from individual sample embeddings."""
    arr = np.asarray(list(vectors), dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError("At least one valid embedding is required for aggregation.")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms > 0, norms, 1.0)
    normalized = arr / safe_norms
    mean = np.mean(normalized, axis=0)
    mean_norm = float(np.linalg.norm(mean))
    if mean_norm == 0.0:
        raise ValueError("Aggregated student embedding has zero norm.")
    return (mean / mean_norm).astype(np.float32).tolist()


def rebuild_student_embedding(student: Student) -> list[float] | None:
    """Recompute and persist normalized student embedding from stored FaceSample vectors."""
    samples = list(
        FaceSample.objects.filter(student=student).exclude(embedding__isnull=True)
    )
    vectors = [s.embedding for s in samples if s.embedding]
    if not vectors:
        student.embedding = None
        student.valid_sample_count = 0
        student.save(update_fields=["embedding", "valid_sample_count", "updated_at"])
        return None

    aggregated = aggregate_embeddings(vectors)
    student.embedding = aggregated
    student.valid_sample_count = len(vectors)
    student.save(update_fields=["embedding", "valid_sample_count", "updated_at"])
    return aggregated


def calibrate_similarity_threshold(save: bool = False) -> dict:
    """Calibrate cosine similarity threshold using enrolled student FaceSample embeddings.

    Compares intra-student (genuine) pairwise sample similarities against inter-student
    (impostor) pairwise sample similarities and selects the threshold maximizing accuracy
    with preference for separating impostors safely.
    """
    students = list(Student.objects.filter(is_active=True).prefetch_related("face_samples"))
    per_student_vectors: list[tuple[int, np.ndarray]] = []
    for student in students:
        vecs = [
            np.asarray(sample.embedding, dtype=np.float32)
            for sample in student.face_samples.all()
            if sample.embedding
        ]
        if vecs:
            mat = np.vstack(vecs)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.where(norms > 0, norms, 1.0)
            per_student_vectors.append((student.pk, mat))

    genuine_scores: list[float] = []
    impostor_scores: list[float] = []

    for i, (_, mat_i) in enumerate(per_student_vectors):
        if mat_i.shape[0] >= 2:
            sim_mat = mat_i @ mat_i.T
            triu = np.triu_indices(mat_i.shape[0], k=1)
            genuine_scores.extend(sim_mat[triu].tolist())
        for j in range(i + 1, len(per_student_vectors)):
            _, mat_j = per_student_vectors[j]
            cross = mat_i @ mat_j.T
            impostor_scores.extend(cross.flatten().tolist())

    if not genuine_scores or not impostor_scores:
        raise ValueError(
            "Calibration requires at least 2 enrolled students with multiple valid face samples."
        )

    genuine_arr = np.asarray(genuine_scores, dtype=np.float32)
    impostor_arr = np.asarray(impostor_scores, dtype=np.float32)

    candidates = np.linspace(0.20, 0.80, 121)
    best_threshold = 0.40
    best_score = -1.0
    best_far = 1.0
    best_frr = 1.0

    for cand in candidates:
        tpr = float(np.mean(genuine_arr >= cand))
        tnr = float(np.mean(impostor_arr < cand))
        balanced_acc = 0.5 * (tpr + tnr)
        if balanced_acc > best_score:
            best_score = balanced_acc
            best_threshold = float(round(float(cand), 3))
            best_far = 1.0 - tnr
            best_frr = 1.0 - tpr

    # Also compute student-centroid vs sample separation as diagnostic reference
    summary = {
        "enrolled_students_evaluated": len(per_student_vectors),
        "genuine_pairs": int(genuine_arr.size),
        "impostor_pairs": int(impostor_arr.size),
        "genuine_min": round(float(np.min(genuine_arr)), 4),
        "genuine_mean": round(float(np.mean(genuine_arr)), 4),
        "genuine_p10": round(float(np.percentile(genuine_arr, 10)), 4),
        "impostor_mean": round(float(np.mean(impostor_arr)), 4),
        "impostor_p99": round(float(np.percentile(impostor_arr, 99)), 4),
        "impostor_max": round(float(np.max(impostor_arr)), 4),
        "recommended_threshold": best_threshold,
        "balanced_accuracy": round(best_score, 4),
        "false_accept_rate": round(best_far, 4),
        "false_reject_rate": round(best_frr, 4),
    }

    if save:
        cfg = SystemSettings.get_solo()
        cfg.face_match_threshold = best_threshold
        cfg.calibrated_at = timezone.now()
        cfg.calibration_summary = summary
        cfg.save(update_fields=["face_match_threshold", "calibrated_at", "calibration_summary", "updated_at"])
        logger.info("Saved calibrated recognition threshold %.3f", best_threshold)

    return summary
