from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional


@dataclass
class CGMPoint:
    timestamp: datetime
    glucose_mmol: float
    note: str = ""


@dataclass
class FingerstickPoint:
    timestamp: datetime
    glucose_mmol: float
    tag: str = ""
    bgm_id: str = ""
    source: str = "table_or_embedded"


@dataclass
class CGMDataset:
    dataset_id: str
    source_type: str  # "sinocare_xlsx" | "standard_csv" | "shanghai_t2dm"
    points: List[CGMPoint]
    sampling_interval_min: float
    fingersticks: List[FingerstickPoint] = field(default_factory=list)
    deid_applied: bool = True
    deid_notes: List[str] = field(default_factory=list)
    ingestion_warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, str] = field(default_factory=dict)
