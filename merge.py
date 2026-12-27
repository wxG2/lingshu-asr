from __future__ import annotations

from typing import Any


def _coerce_ms(value: Any, default: int = -1) -> int:
    try:
        return round(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def _longest_suffix_prefix(left: str, right: str) -> int:
    max_len = min(len(left), len(right))
    for size in range(max_len, 0, -1):
        if left[-size:] == right[:size]:
            return size
    return 0


def _chunk_text_only(utterances: list[dict[str, Any]]) -> bool:
    return bool(utterances) and all(
        _coerce_ms(utt.get("begin_ms"), -1) < 0 or _coerce_ms(utt.get("end_ms"), -1) < 0
        for utt in utterances
    )


def merge_asr_chunk_results(
    chunk_results: list[dict[str, Any]],
    *,
    overlap_ms: int,
) -> dict[str, Any]:
    """Merge chunk-local ASR utterances onto the global timeline."""
    if type(overlap_ms) is not int or overlap_ms < 0:
        raise ValueError("overlap_ms must be a nonnegative integer")
    merged: list[dict[str, Any]] = []
    previous_text = ""
    granularities: list[str] = []

    for chunk_result in chunk_results:
        granularities.append(str(chunk_result.get("timestamp_granularity", "unknown")))
        chunk = chunk_result["chunk"]
        chunk_index = int(chunk.get("index", 0))
        chunk_start_ms = int(chunk.get("start_ms", 0))
        utterances = [dict(utt) for utt in chunk_result.get("utterances", [])]

        if _chunk_text_only(utterances):
            for utterance in utterances:
                text = str(utterance.get("text", ""))
                duplicate = _longest_suffix_prefix(previous_text, text) if chunk_index > 0 else 0
                utterance["text"] = text[duplicate:]
                utterance["begin_ms"] = chunk_start_ms
                utterance["end_ms"] = int(chunk.get("end_ms", chunk_start_ms))
                utterance["chunk_index"] = chunk_index
                utterance["chunk_start_ms"] = chunk_start_ms
                if utterance["text"]:
                    merged.append(utterance)
                    previous_text += utterance["text"]
            continue

        for utterance in utterances:
            local_begin = _coerce_ms(utterance.get("begin_ms"), -1)
            local_end = _coerce_ms(utterance.get("end_ms"), -1)
            local_center = (local_begin + local_end) / 2 if local_begin >= 0 and local_end >= 0 else local_begin
            if chunk_index > 0 and local_center >= 0 and local_center < overlap_ms:
                continue

            if local_begin >= 0:
                utterance["begin_ms"] = chunk_start_ms + local_begin
            if local_end >= 0:
                utterance["end_ms"] = chunk_start_ms + local_end
            utterance["chunk_index"] = chunk_index
            utterance["chunk_start_ms"] = chunk_start_ms
            merged.append(utterance)
            previous_text += str(utterance.get("text", ""))

    merged.sort(key=lambda item: _coerce_ms(item.get("begin_ms"), 0))
    for index, utterance in enumerate(merged, start=1):
        utterance["utt_id"] = index

    return {
        "utterances": merged,
        "text": "".join(str(utt.get("text", "")) for utt in merged),
        "utterance_count": len(merged),
        "timestamp_granularity": (
            "sentence_or_token"
            if granularities and all(item == "sentence" for item in granularities)
            else "chunk_or_mixed"
        ),
    }
