"""Match transcript utterances to pre-computed speaker segments."""

from typing import Any


def _overlap_ms(left_start: int, left_end: int, right_start: int, right_end: int) -> int:
    return max(0, min(left_end, right_end) - max(left_start, right_start))


def assign_speakers_to_utterances(
    utterances: list[dict[str, Any]],
    speaker_segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    assigned = []
    for utterance in utterances:
        item = dict(utterance)
        begin_ms = int(item.get("begin_ms", -1))
        end_ms = int(item.get("end_ms", -1))
        overlaps: dict[str, int] = {}
        for segment in speaker_segments:
            overlap = _overlap_ms(
                begin_ms,
                end_ms,
                int(segment["start_ms"]),
                int(segment["end_ms"]),
            )
            if overlap > 0:
                overlaps[str(segment["speaker_label"])] = overlaps.get(str(segment["speaker_label"]), 0) + overlap

        if not overlaps:
            item["speaker_label"] = "CAMPP_Speaker_0"
            item["speaker_index"] = 0
            item["speaker_source"] = "campp_global_no_overlap"
            assigned.append(item)
            continue

        label = max(overlaps, key=overlaps.get)
        item["speaker_label"] = label
        item["speaker_index"] = int(label.rsplit("_", 1)[-1]) if label.rsplit("_", 1)[-1].isdigit() else 0
        item["speaker_source"] = (
            "campp_global_overlap_mixed" if len(overlaps) > 1 else "campp_global_diarization"
        )
        item["speaker_overlap_ms"] = overlaps
        assigned.append(item)
    return assigned
