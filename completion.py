"""Single-file, single-process adapter for out-of-order recognition results."""

from copy import deepcopy

from merge import merge_asr_chunk_results


class Recording:
    """Collect each zero-based index once. Seal the count after preprocessing."""

    def __init__(self, overlap_ms: int):
        if type(overlap_ms) is not int or overlap_ms < 0:
            raise ValueError("overlap_ms must be a nonnegative integer")
        self._overlap_ms = overlap_ms
        self._expected = None
        self._chunks = {}
        self._emitted = False

    def seal(self, count: int) -> None:
        if type(count) is not int or count < 0:
            raise ValueError("invalid chunk count")
        if self._expected is not None and count != self._expected:
            raise ValueError("chunk count changed")
        if any(index >= count for index in self._chunks):
            raise ValueError("received an unexpected chunk index")
        self._expected = count

    def accept(self, result: dict) -> None:
        chunk = result["chunk"]
        index = chunk["index"]
        if type(index) is not int or index < 0:
            raise ValueError("invalid chunk index")
        if self._expected is not None and index >= self._expected:
            raise ValueError("chunk is outside the sealed range")
        start, end = chunk["start_ms"], chunk["end_ms"]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError("invalid chunk timestamps")
        if index in self._chunks:
            if result != self._chunks[index]:
                raise ValueError("conflicting result at the same index")
            return
        self._chunks[index] = deepcopy(result)

    def take_transcript(self) -> dict | None:
        """Return the first complete merge once. Pending and repeated reads return None."""
        if self._emitted or self._expected is None or len(self._chunks) != self._expected:
            return None
        ordered = [self._chunks[i] for i in range(self._expected)]
        transcript = merge_asr_chunk_results(ordered, overlap_ms=self._overlap_ms)
        self._emitted = True
        return transcript
