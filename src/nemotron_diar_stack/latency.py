"""Streaming settings of Nemotron 3 Diarization. Lengths are in 80 ms encoder frames.

Latency = (chunk_len + chunk_right_context) x 80 ms, processing time not counted. The 0.32, 0.64, 1.04 and
30.4 s rows are the ones of the model card; 4.64 s and 12.64 s use the cache and FIFO of the low-latency row
with a longer chunk.
"""

from dataclasses import asdict, dataclass

FRAME_S = 0.08


@dataclass(frozen=True)
class Latency:
    spkcache_len: int
    fifo_len: int
    chunk_len: int
    chunk_right_context: int
    spkcache_update_period: int

    @property
    def seconds(self) -> float:
        return round((self.chunk_len + self.chunk_right_context) * FRAME_S, 2)

    def apply(self, model) -> None:
        sm = model.sortformer_modules
        for k, v in asdict(self).items():
            setattr(sm, k, v)
        sm._check_streaming_parameters()


LATENCIES: dict[str, Latency] = {
    "0.32s": Latency(264, 264, 3, 1, 222),
    "0.64s": Latency(264, 264, 6, 2, 222),
    "1.04s": Latency(264, 264, 9, 4, 222),
    "4.64s": Latency(264, 264, 50, 8, 222),
    "12.64s": Latency(264, 264, 150, 8, 222),
    "30.4s": Latency(264, 40, 340, 40, 300),
}
