import unittest

from completion import Recording
from demo import example_chunks
from speaker import assign_speakers_to_utterances


class RecordingTests(unittest.TestCase):
    def test_unsealed_and_incomplete_files_wait_then_emit_once(self):
        first, last = example_chunks()
        recording = Recording(1000)
        recording.accept(last)
        self.assertIsNone(recording.take_transcript())
        recording.seal(2)
        recording.accept(last)
        self.assertIsNone(recording.take_transcript())
        recording.accept(first)
        result = recording.take_transcript()
        self.assertEqual(result["text"], "周五去散步吗？好啊。下午见。")
        self.assertEqual([u["begin_ms"] for u in result["utterances"]], [200, 2100, 3500])
        recording.accept(first)
        self.assertIsNone(recording.take_transcript())

    def test_conflicts_cannot_overwrite_a_receipt(self):
        first, last = example_chunks()
        recording = Recording(1000)
        recording.accept(first)
        first["utterances"].clear()
        with self.assertRaises(ValueError):
            recording.accept(first)
        recording.seal(1)
        with self.assertRaises(ValueError):
            recording.accept(last)
        with self.assertRaises(ValueError):
            recording.seal(2)
        self.assertEqual(recording.take_transcript()["utterance_count"], 2)

    def test_text_fallback_removes_a_shared_prefix(self):
        recording = Recording(1000)
        first, last = example_chunks()
        first["utterances"] = [{"text": "走到公园"}]
        last["utterances"] = [{"text": "公园门口。"}]
        for item in [last, first]:
            item.pop("timestamp_granularity")
            recording.accept(item)
        recording.seal(2)
        result = recording.take_transcript()
        self.assertEqual(result["text"], "走到公园门口。")
        self.assertEqual(result["timestamp_granularity"], "chunk_or_mixed")

    def test_zero_chunks_finish_only_when_sealed(self):
        recording = Recording(0)
        self.assertIsNone(recording.take_transcript())
        recording.seal(0)
        self.assertEqual(recording.take_transcript()["utterances"], [])

    def test_segment_assignment_sums_disjoint_intersections(self):
        rows = [{"begin_ms": 0, "end_ms": 100}, {"begin_ms": 200, "end_ms": 300}]
        segments = [
            {"start_ms": 0, "end_ms": 30, "speaker_label": "s_1"},
            {"start_ms": 30, "end_ms": 70, "speaker_label": "s_2"},
            {"start_ms": 70, "end_ms": 100, "speaker_label": "s_1"},
        ]
        mixed, unknown = assign_speakers_to_utterances(rows, segments)
        self.assertEqual(mixed["speaker_label"], "s_1")
        self.assertEqual(mixed["speaker_overlap_ms"], {"s_1": 60, "s_2": 40})
        self.assertEqual(unknown["speaker_source"], "campp_global_no_overlap")
