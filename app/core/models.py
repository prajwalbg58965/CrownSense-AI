from dataclasses import dataclass, field
from enum import Enum
import time


class Risk(str, Enum):
    NORMAL = "normal"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


@dataclass
class Alert:
    kind: str                 # density_high | movement_slowdown | rapid_congestion | unusual_accumulation | critical_persistence | system
    zone: str
    message: str
    risk: Risk = Risk.MODERATE
    status: str = "pending"   # pending | acknowledged | resolved | confirmed | dismissed
    ts: float = field(default_factory=time.time)
    id: int = 0
    count: float | None = None
    limit: int | None = None
    occupancy_pct: float | None = None
    density_per_1k: float | None = None
    density_sqm: float | None = None
    reason: str = ""
    supporting_metrics: dict = field(default_factory=dict)
    frame_jpg: bytes | None = field(default=None, repr=False)
