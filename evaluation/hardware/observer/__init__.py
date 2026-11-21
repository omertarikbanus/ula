"""Read-only Go2 simulator observer and replay GUI.

The package consumes exported telemetry files only.  It has no DDS, shared
memory, device, network or command path.
"""

from .records import (  # noqa: F401
    ArbiterView,
    CsvLayout,
    Frame,
    HistoryFilter,
    MotorView,
    OperatorInputView,
    PlantView,
    controller_path,
    estop_bit_names,
    frame_from_csv,
    frame_from_status,
    freshness,
)
