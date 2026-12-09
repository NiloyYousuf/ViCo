"""ViCo: training-free fine-grained few-shot class-incremental learning with complementary views of a frozen CLIP."""
from .classifier import ViCo, evaluate_benchmark
from .selection import candidate_weights, choose_weights
from .views import FittedViews, ViewConfig, view_scores

__all__ = ["ViCo", "ViewConfig", "FittedViews", "view_scores", "choose_weights", "candidate_weights",
           "evaluate_benchmark"]
__version__ = "1.0.0"
