"""
API routes for the Trust-Aware Financial Advisor system.
"""

from typing import List, Dict, Any
from datetime import datetime
import uuid
from fastapi import APIRouter, HTTPException, BackgroundTasks, Depends
from fastapi.responses import JSONResponse

from .schemas import (
    PredictionRequest, PredictionResponse, ExplanationRequest, ExplanationResponse,
    RiskValidationRequest, RiskValidationResponse, RecommendationRequest, RecommendationResponse,
    HealthCheckResponse, ErrorResponse, ModelInfoResponse, ConversationHistoryRequest,
    ConversationHistoryResponse, BatchPredictionRequest, BatchPredictionResponse,
    FeatureImportanceResponse, UncertaintyAnalysisResponse
)
from ..agents.financial_advisor import TrustAwareFinancialAdvisor
from ..models.prediction_models import PredictionModels
from ..data.data_loader import FinancialDataLoader
from ..utils.logging import app_logger
from ..utils.exceptions import (
    FinancialAdvisorError, DataValidationError, ModelPredictionError,
    ExplainabilityError, UncertaintyEstimationError, RiskValidationError
)


# Create router
router = APIRouter()

# Global instances (in production, use dependency injection)
advisor = None
prediction_models = None
data_loader = None


def get_advisor() -> TrustAwareFinancialAdvisor:
    """Get or create advisor instance."""
    global advisor
    if advisor is None:
        advisor = TrustAwareFinancialAdvisor()
    return advisor


def get_prediction_models() -> PredictionModels:
    """Get or create prediction models instance."""
    global prediction_models
    if prediction_models is None:
        prediction_models = PredictionModels()
        prediction_models.load_models()  # Try to load pre-trained models
    return prediction_models


def get_data_loader() -> FinancialDataLoader:
    """Get or create data loader instance."""
    global data_loader
    if data_loader is None:
        data_loader = FinancialDataLoader()
    return data_loader


@router.get("/health", response_model=HealthCheckResponse)
async def health_check():
    """Health check endpoint."""
    try:
        return HealthCheckResponse(
            status="healthy",
            timestamp=datetime.now(),
            version="1.0.0",
            components={
                "advisor": "ready" if advisor else "not_initialized",
                "prediction_models": "ready" if prediction_models and prediction_models.is_trained else "not_trained",
                "data_loader": "ready"
            }
        )
    except Exception as e:
        app_logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(status_code=500, detail="Health check failed")


@router.post("/predict", response_model=PredictionResponse)
async def predict(
    request: PredictionRequest,
    advisor: TrustAwareFinancialAdvisor = Depends(get_advisor)
):
    """Get comprehensive financial predictions with explanations."""
    try:
        # Convert client profile to dict
        client_data = request.client_profile.dict()
        
        # Get comprehensive advice
        result = await advisor.get_comprehensive_advice(client_data)
        
        return PredictionResponse(**result)
        
    except DataValidationError as e:
        app_logger.error(f"Data validation error in prediction: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Data validation error: {str(e)}")
    except ModelPredictionError as e:
        app_logger.error(f"Model prediction error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
    except Exception as e:
        app_logger.error(f"Unexpected error in prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")


@router.post("/explain", response_model=ExplanationResponse)
async def explain(
    request: ExplanationRequest,
    advisor: TrustAwareFinancialAdvisor = Depends(get_advisor)
):
    """Get explanations for predictions."""
    try:
        # Generate explanations
        if request.explanation_type.lower() == "shap":
            explanations = advisor.shap_explainer.explain_predictions(
                [request.feature_values], request.feature_names
            )
        elif request.explanation_type.lower() == "lime":
            explanations = advisor.lime_explainer.explain_predictions(
                [request.feature_values], request.feature_names
            )
        else:
            raise HTTPException(status_code=400, detail="Explanation type must be 'shap' or 'lime'")
        
        # Get the first instance explanation
        instance_key = f"instance_0"
        instance_explanation = explanations.get(instance_key, {})
        
        # Generate summary
        if request.explanation_type.lower() == "shap":
            summary = advisor.shap_explainer.get_explanation_summary(explanations)
        else:
            summary = advisor.lime_explainer.generate_explanation_summary(explanations)
        
        return ExplanationResponse(
            client_id=request.client_id,
            explanation_type=request.explanation_type,
            feature_importance=instance_explanation.get('feature_contributions', {}),
            top_contributors=instance_explanation.get('top_positive_contributors', []) + 
                           instance_explanation.get('top_negative_contributors', []),
            explanation_summary=summary,
            plots={}  # Add plots if needed
        )
        
    except ExplainabilityError as e:
        app_logger.error(f"Explainability error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")
    except Exception as e:
        app_logger.error(f"Unexpected error in explanation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Explanation failed: {str(e)}")


@router.post("/validate-risk", response_model=RiskValidationResponse)
async def validate_risk(
    request: RiskValidationRequest,
    advisor: TrustAwareFinancialAdvisor = Depends(get_advisor)
):
    """Validate risk alignment for client profile."""
    try:
        # Convert client profile to dict
        client_data = request.client_profile.dict()
        
        # Validate risk
        validation_result = advisor.risk_validator.validate_client_profile(
            client_data, request.predicted_risk_tolerance
        )
        
        return RiskValidationResponse(
            client_id=request.client_profile.client_id,
            alignment_score=validation_result['alignment_score'],
            warnings=validation_result['warnings'],
            errors=validation_result['errors'],
            recommendations=validation_result['recommendations'],
            compliance_status=validation_result['compliance_status'],
            risk_profile=validation_result['risk_profile'],
            validation_timestamp=validation_result['validation_timestamp']
        )
        
    except RiskValidationError as e:
        app_logger.error(f"Risk validation error: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Risk validation failed: {str(e)}")
    except Exception as e:
        app_logger.error(f"Unexpected error in risk validation: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Risk validation failed: {str(e)}")


@router.post("/recommendations", response_model=RecommendationResponse)
async def get_recommendations(
    request: RecommendationRequest,
    advisor: TrustAwareFinancialAdvisor = Depends(get_advisor)
):
    """Get personalized recommendations."""
    try:
        # Convert client profile to dict
        client_data = request.client_profile.dict()
        
        # Add predictions to client data
        client_data.update({
            'risk_tolerance_1_10': request.risk_tolerance,
            'trust_in_institutions_1_10': request.trust_in_institutions,
            'user_satisfaction_1_5': request.user_satisfaction
        })
        
        # Get comprehensive advice (includes recommendations)
        result = await advisor.get_comprehensive_advice(client_data)
        
        return RecommendationResponse(
            client_id=request.client_profile.client_id,
            recommendations=result['recommendations'],
            reasoning_steps=result['reasoning_chain'] if request.include_reasoning else [],
            confidence_score=result['confidence_score'],
            timestamp=result['timestamp']
        )
        
    except Exception as e:
        app_logger.error(f"Error generating recommendations: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Recommendation generation failed: {str(e)}")


@router.get("/models/info", response_model=ModelInfoResponse)
async def get_model_info(
    prediction_models: PredictionModels = Depends(get_prediction_models)
):
    """Get information about trained models."""
    try:
        info = prediction_models.get_model_info()
        
        return ModelInfoResponse(
            model_status=info['status'],
            targets=info.get('targets', []),
            models_per_target=info.get('models_per_target', {}),
            last_trained=None  # Add timestamp if available
        )
        
    except Exception as e:
        app_logger.error(f"Error getting model info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get model information")


@router.get("/conversation/{client_id}", response_model=ConversationHistoryResponse)
async def get_conversation_history(
    client_id: str,
    limit: int = 10,
    advisor: TrustAwareFinancialAdvisor = Depends(get_advisor)
):
    """Get conversation history for a client."""
    try:
        history = await advisor.get_conversation_history(client_id)
        
        # Limit results
        limited_history = history[-limit:] if len(history) > limit else history
        
        return ConversationHistoryResponse(
            client_id=client_id,
            messages=limited_history,
            total_count=len(history)
        )
        
    except Exception as e:
        app_logger.error(f"Error getting conversation history: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get conversation history")


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def batch_predict(
    request: BatchPredictionRequest,
    background_tasks: BackgroundTasks,
    advisor: TrustAwareFinancialAdvisor = Depends(get_advisor)
):
    """Process batch predictions."""
    try:
        batch_id = str(uuid.uuid4())
        results = []
        
        # Process each client profile
        for client_profile in request.client_profiles:
            client_data = client_profile.dict()
            
            # Get predictions (simplified for batch processing)
            try:
                result = await advisor.get_comprehensive_advice(client_data)
                results.append(PredictionResponse(**result))
            except Exception as e:
                app_logger.error(f"Error processing client {client_profile.client_id}: {str(e)}")
                # Continue with other clients
                continue
        
        # Generate summary
        summary = {
            'total_clients': len(request.client_profiles),
            'successful_predictions': len(results),
            'failed_predictions': len(request.client_profiles) - len(results),
            'average_confidence': sum(r.confidence_score for r in results) / len(results) if results else 0
        }
        
        return BatchPredictionResponse(
            batch_id=batch_id,
            results=results,
            summary=summary,
            timestamp=datetime.now().isoformat()
        )
        
    except Exception as e:
        app_logger.error(f"Error in batch prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")


@router.get("/models/feature-importance/{target}", response_model=FeatureImportanceResponse)
async def get_feature_importance(
    target: str,
    prediction_models: PredictionModels = Depends(get_prediction_models),
    data_loader: FinancialDataLoader = Depends(get_data_loader)
):
    """Get feature importance for a specific target."""
    try:
        # Load sample data to get feature names
        sample_data = data_loader.create_sample_data(1)
        preprocessor = data_loader.preprocessor
        preprocessor.fit(sample_data)
        feature_names = preprocessor.get_feature_names()
        
        # Get feature importance
        importance = prediction_models.get_feature_importance(target, feature_names)
        
        # Get top features
        sorted_importance = sorted(importance.items(), key=lambda x: x[1], reverse=True)
        top_features = sorted_importance[:10]
        
        return FeatureImportanceResponse(
            target=target,
            feature_importance=importance,
            top_features=top_features
        )
        
    except Exception as e:
        app_logger.error(f"Error getting feature importance: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get feature importance")


@router.post("/uncertainty-analysis", response_model=UncertaintyAnalysisResponse)
async def uncertainty_analysis(
    request: PredictionRequest,
    advisor: TrustAwareFinancialAdvisor = Depends(get_advisor)
):
    """Get detailed uncertainty analysis."""
    try:
        # Convert client profile to dict
        client_data = request.client_profile.dict()
        
        # Process data
        df = advisor.data_loader.create_sample_data(1)
        df.iloc[0] = client_data
        X_processed, _ = advisor.preprocessor.transform(df)
        
        # Get uncertainty estimates
        uncertainty = advisor.prediction_models.estimate_uncertainty(X_processed[0])
        
        # Create confidence intervals (simplified)
        confidence_intervals = {}
        for target, uncertainty_val in uncertainty.items():
            # Get prediction
            predictions = advisor.prediction_models.predict_all(X_processed[0])
            pred_val = predictions.get(target, 0)
            
            # Create 95% confidence interval
            margin = uncertainty_val * 1.96  # 95% CI
            confidence_intervals[target] = {
                'lower': max(0, pred_val - margin),
                'upper': pred_val + margin,
                'margin': margin
            }
        
        # Identify uncertainty sources
        uncertainty_sources = {}
        for target, uncertainty_val in uncertainty.items():
            if uncertainty_val > 0.5:
                uncertainty_sources[target] = "high_model_disagreement"
            elif uncertainty_val > 0.2:
                uncertainty_sources[target] = "moderate_uncertainty"
            else:
                uncertainty_sources[target] = "low_uncertainty"
        
        # Generate recommendations based on uncertainty
        recommendations = []
        for target, uncertainty_val in uncertainty.items():
            if uncertainty_val > 0.5:
                recommendations.append(f"High uncertainty in {target} prediction - additional data recommended")
            elif uncertainty_val > 0.2:
                recommendations.append(f"Moderate uncertainty in {target} - consider validation")
        
        return UncertaintyAnalysisResponse(
            client_id=request.client_profile.client_id,
            uncertainty_estimates=uncertainty,
            confidence_intervals=confidence_intervals,
            uncertainty_sources=uncertainty_sources,
            recommendations=recommendations
        )
        
    except Exception as e:
        app_logger.error(f"Error in uncertainty analysis: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Uncertainty analysis failed: {str(e)}")


@router.exception_handler(FinancialAdvisorError)
async def financial_advisor_exception_handler(request, exc: FinancialAdvisorError):
    """Handle financial advisor specific exceptions."""
    app_logger.error(f"Financial advisor error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="FinancialAdvisorError",
            message=str(exc),
            timestamp=datetime.now()
        ).dict()
    )


@router.exception_handler(DataValidationError)
async def data_validation_exception_handler(request, exc: DataValidationError):
    """Handle data validation exceptions."""
    app_logger.error(f"Data validation error: {str(exc)}")
    return JSONResponse(
        status_code=400,
        content=ErrorResponse(
            error="DataValidationError",
            message=str(exc),
            timestamp=datetime.now()
        ).dict()
    )


@router.exception_handler(ModelPredictionError)
async def model_prediction_exception_handler(request, exc: ModelPredictionError):
    """Handle model prediction exceptions."""
    app_logger.error(f"Model prediction error: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content=ErrorResponse(
            error="ModelPredictionError",
            message=str(exc),
            timestamp=datetime.now()
        ).dict()
    )
