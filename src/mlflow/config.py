from dataclasses import dataclass
from typing import Optional


@dataclass
class MLflowConfig:
  experiment_name: str
  run_name: Optional[str] = None
  tracking_uri: Optional[str] = None
  log_metrics_interval: int = 1
  log_system_metrics: bool = True
  log_artifacts: bool = True
  register_model_name: Optional[str] = None

