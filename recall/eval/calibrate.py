"""Evaluation entry points for per-embedder gap-threshold calibration."""
from __future__ import annotations

from recall.application.calibration_files import EVAL_DIR as EVAL_DIR
from recall.application.calibration_files import CalibrationReport, calibrate
from recall.calibration import best_threshold
from recall.calibration_sampling import CALIBRATION_DENSE_K as CALIBRATION_DENSE_K
from recall.calibration_sampling import load_labeled_queries as load_labeled_queries
from recall.calibration_sampling import load_query_sets as load_query_sets
from recall.calibration_sampling import loo_threshold_rates, measure_top_cosines


Calibration = CalibrationReport  # backward-compat alias (pre-v0.2 name)

__all__ = ["Calibration", "CalibrationReport", "best_threshold", "calibrate",
           "loo_threshold_rates", "measure_top_cosines"]
