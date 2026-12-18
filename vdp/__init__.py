"""vision-decoder-probe: probe VLM decoder residual streams during prefill."""

from vdp.hooks import EarlyStopSignal, ResidualTap, run_with_early_stop
from vdp.sink import DecoderBatch, VtbFeatureSink
from vdp.types import DepthSchedule, ImageSpan, ParentSpec, PreparedBatch

__all__ = [
    "DecoderBatch",
    "DepthSchedule",
    "EarlyStopSignal",
    "ImageSpan",
    "ParentSpec",
    "PreparedBatch",
    "ResidualTap",
    "VtbFeatureSink",
    "run_with_early_stop",
]
