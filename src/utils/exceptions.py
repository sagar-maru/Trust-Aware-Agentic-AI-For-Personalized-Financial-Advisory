"""
Custom exceptions for the Trust-Aware Financial Advisor system.
"""


class FinancialAdvisorError(Exception):
    """Base exception for the Financial Advisor system."""
    pass


class DataValidationError(FinancialAdvisorError):
    """Raised when data validation fails."""
    pass


class ModelPredictionError(FinancialAdvisorError):
    """Raised when model prediction fails."""
    pass


class ExplainabilityError(FinancialAdvisorError):
    """Raised when explainability generation fails."""
    pass


class UncertaintyEstimationError(FinancialAdvisorError):
    """Raised when uncertainty estimation fails."""
    pass


class RiskValidationError(FinancialAdvisorError):
    """Raised when risk validation fails."""
    pass


class ReasoningError(FinancialAdvisorError):
    """Raised when iterative reasoning fails."""
    pass


class ConfigurationError(FinancialAdvisorError):
    """Raised when configuration is invalid."""
    pass


class ComplianceError(FinancialAdvisorError):
    """Raised when compliance check fails."""
    pass


class AgentExecutionError(FinancialAdvisorError):
    """Raised when agent execution fails."""
    pass


class MemoryError(FinancialAdvisorError):
    """Raised when memory operations fail."""
    pass


class APIError(FinancialAdvisorError):
    """Raised when API operations fail."""
    pass
