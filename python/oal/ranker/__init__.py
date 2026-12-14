"""The numerical candidate ranker: forked-continuation demonstrations, a
bootstrapped ensemble of small MLPs, calibration checks and a fallback policy."""

from oal.ranker.calibration import (
    brier_score,
    brier_score_from_fractions,
    calibration_report,
    expected_calibration_error,
    reliability_bins,
)
from oal.ranker.demonstrations import DemoConfig, DemoDataset, generate_demonstrations
from oal.ranker.model import (
    RankerConfig,
    RankerEnsemble,
    RankerPolicy,
    candidate_features,
    feature_dim,
    load_ranker,
    predict_dataset,
    ranking_quality,
    save_ranker,
    train_ranker,
)

__all__ = [
    "DemoConfig",
    "DemoDataset",
    "RankerConfig",
    "RankerEnsemble",
    "RankerPolicy",
    "brier_score",
    "brier_score_from_fractions",
    "calibration_report",
    "candidate_features",
    "expected_calibration_error",
    "feature_dim",
    "generate_demonstrations",
    "load_ranker",
    "predict_dataset",
    "ranking_quality",
    "reliability_bins",
    "save_ranker",
    "train_ranker",
]
