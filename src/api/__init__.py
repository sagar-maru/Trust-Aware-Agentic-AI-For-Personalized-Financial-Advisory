"""
API module for the Trust-Aware Financial Advisor system.
"""

from .main import app
from .routes import router
from .schemas import (
    ClientProfile, PredictionRequest, PredictionResponse,
    ExplanationRequest, ExplanationResponse, RiskValidationRequest,
    RiskValidationResponse, RecommendationRequest, RecommendationResponse,
    HealthCheckResponse, ErrorResponse, ModelInfoResponse,
    ConversationHistoryRequest, ConversationHistoryResponse,
    BatchPredictionRequest, BatchPredictionResponse,
    FeatureImportanceResponse, UncertaintyAnalysisResponse
)

__all__ = [
    "app",
    "router",
    "ClientProfile",
    "PredictionRequest",
    "PredictionResponse",
    "ExplanationRequest",
    "ExplanationResponse",
    "RiskValidationRequest",
    "RiskValidationResponse",
    "RecommendationRequest",
    "RecommendationResponse",
    "HealthCheckResponse",
    "ErrorResponse",
    "ModelInfoResponse",
    "ConversationHistoryRequest",
    "ConversationHistoryResponse",
    "BatchPredictionRequest",
    "BatchPredictionResponse",
    "FeatureImportanceResponse",
    "UncertaintyAnalysisResponse"
]
