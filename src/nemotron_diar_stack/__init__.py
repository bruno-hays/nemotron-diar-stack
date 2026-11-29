"""Stack two copies of NVIDIA Nemotron 3 Diarization to follow up to 14 speakers, without training."""

from nemotron_diar_stack.diarizer import StackedDiarizer, load_model, probs_to_segments, write_rttm
from nemotron_diar_stack.latency import LATENCIES

__all__ = ["LATENCIES", "StackedDiarizer", "load_model", "probs_to_segments", "write_rttm"]
