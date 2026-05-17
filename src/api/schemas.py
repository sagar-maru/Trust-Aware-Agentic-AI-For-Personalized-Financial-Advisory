"""
Pydantic schemas for the Trust-Aware Financial Advisor API.
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
from pydantic import BaseModel, Field, validator


class ClientProfile(BaseModel):
    """Client profile schema."""
    client_id: str = Field(..., description="Unique client identifier")
    age: int = Field(..., ge=18, le=120, description="Client age")
    employment_status: str = Field(..., description="Employment status")
    annual_income_usd: float = Field(..., ge=0, description="Annual income in USD")
    marital_status: str = Field(..., description="Marital status")
    dependents_count: int = Field(..., ge=0, description="Number of dependents")
    credit_score: Optional[float] = Field(None, ge=300, le=850, description="Credit score")
    total_debt_usd: float = Field(..., ge=0, description="Total debt in USD")
    monthly_expenses_usd: float = Field(..., ge=0, description="Monthly expenses in USD")
    emergency_fund_months: int = Field(..., ge=0, description="Emergency fund in months")
    investment_portfolio_usd: float = Field(..., ge=0, description="Investment portfolio value in USD")
    primary_goal: str = Field(..., description="Primary financial goal")
    time_horizon_years: int = Field(..., ge=1, description="Time horizon in years")
    target_amount_usd: float = Field(..., ge=0, description="Target amount in USD")
    preferred_channel: str = Field(..., description="Preferred communication channel")
    checkin_frequency: str = Field(..., description="Check-in frequency")
    session_duration_min: int = Field(..., ge=0, description="Session duration in minutes")
    topics_discussed: str = Field(..., description="Topics discussed")
    recommended_products: str = Field(..., description="Recommended products")
    
    @validator('employment_status')
    def validate_employment_status(cls, v):
        valid_statuses = ['Salaried', 'Self-Employed', 'Retired', 'Student', 'Unemployed']
        if v not in valid_statuses:
            raise ValueError(f"Employment status must be one of: {valid_statuses}")
        return v
    
    @validator('marital_status')
    def validate_marital_status(cls, v):
        valid_statuses = ['Single', 'Married', 'Divorced', 'Widowed']
        if v not in valid_statuses:
            raise ValueError(f"Marital status must be one of: {valid_statuses}")
        return v


class PredictionRequest(BaseModel):
    """Request schema for predictions."""
    client_profile: ClientProfile
    include_explanations: bool = Field(True, description="Include explainability analysis")
    include_uncertainty: bool = Field(True, description="Include uncertainty estimates")
    include_risk_validation: bool = Field(True, description="Include risk validation")
    include_reasoning: bool = Field(True, description="Include iterative reasoning")


class PredictionResponse(BaseModel):
    """Response schema for predictions."""
    client_id: str
    predictions: Dict[str, float]
    uncertainty_estimates: Optional[Dict[str, float]] = None
    explanations: Optional[Dict[str, Any]] = None
    risk_validation: Optional[Dict[str, Any]] = None
    recommendations: List[Dict[str, Any]]
    reasoning_chain: List[str]
    confidence_score: float
    timestamp: str


class ExplanationRequest(BaseModel):
    """Request schema for explanations."""
    client_id: str
    feature_values: List[float]
    feature_names: List[str]
    explanation_type: str = Field("shap", description="Type of explanation: 'shap' or 'lime'")


class ExplanationResponse(BaseModel):
    """Response schema for explanations."""
    client_id: str
    explanation_type: str
    feature_importance: Dict[str, float]
    top_contributors: List[Dict[str, Any]]
    explanation_summary: str
    plots: Dict[str, str]  # Base64 encoded plots


class RiskValidationRequest(BaseModel):
    """Request schema for risk validation."""
    client_profile: ClientProfile
    predicted_risk_tolerance: float


class RiskValidationResponse(BaseModel):
    """Response schema for risk validation."""
    client_id: str
    alignment_score: float
    warnings: List[str]
    errors: List[str]
    recommendations: List[str]
    compliance_status: str
    risk_profile: str
    validation_timestamp: str


class RecommendationRequest(BaseModel):
    """Request schema for recommendations."""
    client_profile: ClientProfile
    risk_tolerance: float
    trust_in_institutions: float
    user_satisfaction: float
    include_reasoning: bool = True


class RecommendationResponse(BaseModel):
    """Response schema for recommendations."""
    client_id: str
    recommendations: List[Dict[str, Any]]
    reasoning_steps: List[str]
    confidence_score: float
    timestamp: str


class HealthCheckResponse(BaseModel):
    """Health check response."""
    status: str
    timestamp: datetime
    version: str
    components: Dict[str, str]


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str
    message: str
    timestamp: datetime
    details: Optional[Dict[str, Any]] = None


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_status: str
    targets: List[str]
    models_per_target: Dict[str, Dict[str, Any]]
    last_trained: Optional[datetime] = None


class ConversationHistoryRequest(BaseModel):
    """Request schema for conversation history."""
    client_id: str
    limit: int = Field(10, ge=1, le=100, description="Number of recent messages to retrieve")


class ConversationHistoryResponse(BaseModel):
    """Response schema for conversation history."""
    client_id: str
    messages: List[Dict[str, Any]]
    total_count: int


class BatchPredictionRequest(BaseModel):
    """Request schema for batch predictions."""
    client_profiles: List[ClientProfile]
    include_explanations: bool = False
    include_uncertainty: bool = True
    include_risk_validation: bool = True


class BatchPredictionResponse(BaseModel):
    """Response schema for batch predictions."""
    batch_id: str
    results: List[PredictionResponse]
    summary: Dict[str, Any]
    timestamp: str


class FeatureImportanceResponse(BaseModel):
    """Response schema for feature importance."""
    target: str
    feature_importance: Dict[str, float]
    top_features: List[Dict[str, float]]


class UncertaintyAnalysisResponse(BaseModel):
    """Response schema for uncertainty analysis."""
    client_id: str
    uncertainty_estimates: Dict[str, float]
    confidence_intervals: Dict[str, Dict[str, float]]
    uncertainty_sources: Dict[str, str]
    recommendations: List[str]
