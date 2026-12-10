from __future__ import annotations


class EquityRiskModelError(Exception):
    """Base exception for all errors raised by ``equity_risk_model``."""


class DimensionMismatchError(EquityRiskModelError):
    """Raised when the shapes or indices of model inputs are inconsistent."""


class NotPositiveSemiDefiniteError(EquityRiskModelError):
    """Raised when a covariance matrix is not positive semi-definite."""
