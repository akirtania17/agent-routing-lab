"""routing_lab: a configurable simulation suite for multi-agent routing strategies."""
from .config import Config, from_dict, load_json, dump_json
from .experiments import run_experiment
from . import report

__all__ = ["Config", "from_dict", "load_json", "dump_json", "run_experiment", "report"]
