"""Synthetic example. Timestamps inside each result are local to its chunk."""

from completion import Recording
from speaker import assign_speakers_to_utterances


def example_chunks():
    return [
        {
            "chunk": {"index": 0, "start_ms": 0, "end_ms": 3000},
            "timestamp_granularity": "sentence",
            "utterances": [
                {"text": "周五去散步吗？", "begin_ms": 200, "end_ms": 1200},
                {"text": "好啊。", "begin_ms": 2100, "end_ms": 2600},
            ],
        },
        {
            "chunk": {"index": 1, "start_ms": 2000, "end_ms": 5000},
            "timestamp_granularity": "sentence",
            "utterances": [
                {"text": "好啊。", "begin_ms": 100, "end_ms": 600},
                {"text": "下午见。", "begin_ms": 1500, "end_ms": 2300},
            ],
        },
    ]


def main():
    first, last = example_chunks()
    recording = Recording(overlap_ms=1000)
    recording.accept(last)
    recording.accept(last)
    recording.seal(2)
    print("末片先到，重复投递后可结算吗？", recording.take_transcript() is not None)
    recording.accept(first)
    transcript = recording.take_transcript()
    segments = [
        {"start_ms": 0, "end_ms": 1300, "speaker_label": "speaker_1"},
        {"start_ms": 2000, "end_ms": 2800, "speaker_label": "speaker_2"},
        {"start_ms": 3200, "end_ms": 4600, "speaker_label": "speaker_1"},
    ]
    for row in assign_speakers_to_utterances(transcript["utterances"], segments):
        print(f"{row['begin_ms']:4}–{row['end_ms']:4} ms  {row['speaker_label']}  {row['text']}")


if __name__ == "__main__":
    main()
