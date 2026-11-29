"""Privacy gate for filtering sensitive windows, domains, and secrets."""

from ghosttrace.privacy.privacy_gate import evaluate_privacy, shannon_entropy

__all__ = ["evaluate_privacy", "shannon_entropy"]
