"""Score the frozen 30-sign pilot. Evidence collection verifies provenance."""
import math


def _name(value):
    return isinstance(value, str) and bool(value.strip())


def evaluate_gate(model_id, labels, unseen, external, live, *, prediction_labels=None):
    """Reject incomplete or mismatched reports. Explicit nulls denote rejection
    (prediction) and timeout (ms). Times include slow and rejected responses.
    """
    reasons = []
    result = dict(model_id=model_id, passed=False, reasons=reasons,
                  unseen=None, external=None, live=[], under_2000ms=0)
    if not _name(model_id):
        reasons.append("A frozen model ID is required.")
    if (not isinstance(labels, list) or len(labels) != 30 or
            not all(map(_name, labels)) or len({s.strip() for s in labels}) != 30):
        reasons.append("Freeze exactly 30 distinct sign labels.")
    if reasons:
        return result
    vocabulary = set(labels)
    allowed = prediction_labels or labels

    def score(report, source, webcam=False):
        if not isinstance(report, dict) or report.get("model_id") != model_id:
            reasons.append(f"{source}: missing report or different model ID.")
            return None
        trials = report.get("trials")
        if not isinstance(trials, list) or not trials or (webcam and len(trials) != 30):
            reasons.append(f"{source}: incomplete trials.")
            return None
        seen = set()
        correct = rejected = fast = 0
        for index, row in enumerate(trials, 1):
            if (not isinstance(row, dict) or not _name(row.get("target")) or
                    row["target"] not in vocabulary or "prediction" not in row or
                    (row["prediction"] is not None and row["prediction"] not in allowed)):
                reasons.append(f"{source}: invalid target or prediction at trial {index}.")
                return None
            seen.add(row["target"])
            correct += row["prediction"] == row["target"]
            rejected += row["prediction"] is None
            if webcam:
                ms = row.get("ms")
                if "ms" in row and ms is None and row["prediction"] is None:
                    continue  # Timeout
                if (type(ms) not in (float, int) or ms < 0 or
                        (isinstance(ms, float) and not math.isfinite(ms))):
                    reasons.append(f"{source}: invalid response time at trial {index}.")
                    return None
                fast += ms < 2000
        if seen != vocabulary:
            reasons.append(f"{source}: trials must cover all 30 frozen signs.")
        total = len(trials)
        stats = dict(total=total, correct=correct, rejected=rejected,
                     wrong=total - correct - rejected, accuracy=correct / total)
        if webcam:
            stats.update(participant=report["participant"], under_2000ms=fast)
        return stats

    for name, report, minimum in (("unseen", unseen, 90), ("external", external, 80)):
        stats = result[name] = score(report, name)
        if stats and 100 * stats["correct"] < minimum * stats["total"]:
            reasons.append(f"{name}: accuracy below {minimum}%.")
    if not isinstance(external, dict) or not all(
            external.get(key) is True for key in ("reviewed", "independent")):
        reasons.append("External clips need verified meanings and independent sources.")

    if not isinstance(live, list) or len(live) != 3:
        reasons.append("Three webcam participant reports are required.")
        return result
    participants = set()
    for report in live:
        participant = report.get("participant") if isinstance(report, dict) else None
        if not _name(participant) or participant.strip().casefold() in participants:
            reasons.append("Webcam participants need distinct nonempty IDs.")
            continue
        participants.add(participant.strip().casefold())
        stats = score(report, f"Webcam {participant}", webcam=True)
        if stats:
            result["live"].append(stats)
            result["under_2000ms"] += stats["under_2000ms"]
            if stats["correct"] < 26:
                reasons.append(f"Webcam {participant}: fewer than 26 of 30 correct.")
    if result["under_2000ms"] < 86:
        reasons.append("Fewer than 86 of 90 webcam responses under 2000 ms.")
    result["passed"] = not reasons
    return result
