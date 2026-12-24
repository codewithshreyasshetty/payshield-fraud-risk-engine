"""PayShield — real-time payment fraud & risk scoring engine (synthetic data only)."""

from .engine import RiskEngine, haversine_km
from .evaluation import evaluate_transactions, run_evaluation
from .generator import generate_dataset
from .models import Decision, Reason, Transaction, ValidationError

__all__ = [
    "Decision",
    "Reason",
    "RiskEngine",
    "Transaction",
    "ValidationError",
    "evaluate_transactions",
    "generate_dataset",
    "haversine_km",
    "run_evaluation",
]

__version__ = "1.0.0"
