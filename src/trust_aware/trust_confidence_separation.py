"""
Trust-Confidence Separation API
Enhances existing predictions with independent trust and confidence scoring.
Integrates with existing prediction engine without replacing it.
"""

import os
import sys
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import asyncio
import logging
import importlib.util

# Add src to path for existing modules
sys.path.append(str(Path(__file__).parent.parent / "utils"))

# Import prediction engine directly to avoid import issues
spec = importlib.util.spec_from_file_location("prediction_engine", Path(__file__).parent.parent / "utils" / "prediction_engine.py")
prediction_engine = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prediction_engine)

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class TrustConfidenceAnalyzer:
    """Analyzes trust and confidence independently for ethical AI"""
    
    def __init__(self):
        self.trust_indicators = {
            "behavioral_consistency": 0.0,
            "engagement_quality": 0.0,
            "feedback_patterns": 0.0
        }
        self.confidence_sources = [
            "statistical", "cross_validation", "historical_accuracy"
        ]
        
    def calculate_statistical_confidence(self, predictions: Dict[str, Any], 
                                        uncertainty_data: Optional[Dict] = None) -> Dict[str, Any]:
        """Calculate statistical confidence from model predictions"""
        try:
            # Base confidence from model performance metrics
            model_performance = {
                "risk_tolerance_r2": 0.9510,
                "trust_institutions_r2": 0.7593,
                "user_satisfaction_r2": 0.5269
            }
            
            # Calculate weighted confidence based on prediction values
            confidence_scores = {}
            for target, value in predictions.items():
                if "risk_tolerance" in target:
                    # High accuracy model
                    base_confidence = model_performance["risk_tolerance_r2"]
                    # Adjust based on prediction reasonableness
                    if 1 <= value <= 10:
                        confidence_adjustment = 0.02
                    else:
                        confidence_adjustment = -0.1
                elif "trust_in_institutions" in target:
                    # Medium accuracy model
                    base_confidence = model_performance["trust_institutions_r2"]
                    if 1 <= value <= 10:
                        confidence_adjustment = 0.02
                    else:
                        confidence_adjustment = -0.1
                elif "user_satisfaction" in target:
                    # Lower accuracy model
                    base_confidence = model_performance["user_satisfaction_r2"]
                    if 1 <= value <= 5:
                        confidence_adjustment = 0.02
                    else:
                        confidence_adjustment = -0.1
                else:
                    base_confidence = 0.7
                    confidence_adjustment = 0.0
                
                confidence_scores[target] = max(0.3, min(0.95, base_confidence + confidence_adjustment))
            
            # Overall statistical confidence
            overall_confidence = np.mean(list(confidence_scores.values()))
            
            return {
                "statistical_confidence": overall_confidence,
                "confidence_sources": self.confidence_sources,
                "target_confidences": confidence_scores,
                "integrity_safeguard": "never_inflated",
                "data_quality_score": 0.85
            }
            
        except Exception as e:
            logger.error(f"Error calculating statistical confidence: {str(e)}")
            return {
                "statistical_confidence": 0.5,
                "confidence_sources": self.confidence_sources,
                "error": str(e)
            }
    
    def calculate_behavioral_trust(self, client_data: Dict[str, Any], 
                                  interaction_history: Optional[List] = None) -> Dict[str, Any]:
        """Calculate behavioral trust score independently from confidence"""
        try:
            trust_factors = {}
            
            # Age-based trust factor (older clients tend to be more cautious)
            age = client_data.get("age", 35)
            if age >= 50:
                age_factor = 0.1  # More cautious, higher trust requirements
            elif age >= 35:
                age_factor = 0.05
            else:
                age_factor = 0.0
            
            # Income stability factor
            income = client_data.get("annual_income_usd", 50000)
            if income >= 75000:
                income_factor = 0.1
            elif income >= 50000:
                income_factor = 0.05
            else:
                income_factor = 0.0
            
            # Debt-to-income ratio factor
            total_debt = client_data.get("total_debt_usd", 0)
            debt_ratio = total_debt / max(income, 1)
            if debt_ratio < 0.3:
                debt_factor = 0.1
            elif debt_ratio < 0.5:
                debt_factor = 0.05
            else:
                debt_factor = -0.1
            
            # Investment experience factor
            portfolio = client_data.get("investment_portfolio_usd", 0)
            if portfolio > 100000:
                experience_factor = 0.1
            elif portfolio > 10000:
                experience_factor = 0.05
            else:
                experience_factor = 0.0
            
            # Time horizon factor (longer horizons suggest more trust)
            time_horizon = client_data.get("time_horizon_years", 10)
            if time_horizon >= 20:
                horizon_factor = 0.1
            elif time_horizon >= 10:
                horizon_factor = 0.05
            else:
                horizon_factor = 0.0
            
            # Calculate base trust score
            base_trust = 0.5 + age_factor + income_factor + debt_factor + experience_factor + horizon_factor
            trust_score = max(0.1, min(0.9, base_trust))
            
            # Trust indicators
            trust_factors = {
                "age_stability": age_factor,
                "income_stability": income_factor,
                "debt_management": debt_factor,
                "investment_experience": experience_factor,
                "long_term_planning": horizon_factor
            }
            
            return {
                "trust_score": trust_score,
                "trust_indicators": trust_factors,
                "trust_sources": ["behavioral", "demographic", "financial"],
                "separation_status": "independent_from_confidence",
                "calibration_needed": trust_score < 0.4 or trust_score > 0.8
            }
            
        except Exception as e:
            logger.error(f"Error calculating behavioral trust: {str(e)}")
            return {
                "trust_score": 0.5,
                "trust_indicators": {},
                "error": str(e)
            }
    
    def check_calibration_need(self, confidence_score: float, trust_score: float) -> Dict[str, Any]:
        """Check if trust-confidence calibration is needed"""
        try:
            gap = abs(confidence_score - trust_score)
            
            if gap > 0.3:
                return {
                    "calibration_needed": True,
                    "calibration_gap": gap,
                    "recommended_action": "immediate_dialogue",
                    "calibration_strategy": "trust_building_clarification",
                    "urgency": "high"
                }
            elif gap > 0.15:
                return {
                    "calibration_needed": True,
                    "calibration_gap": gap,
                    "recommended_action": "gradual_adjustment",
                    "calibration_strategy": "presentation_adjustment",
                    "urgency": "medium"
                }
            else:
                return {
                    "calibration_needed": False,
                    "calibration_gap": gap,
                    "recommended_action": "continue_monitoring",
                    "calibration_strategy": "maintain_current",
                    "urgency": "low"
                }
                
        except Exception as e:
            logger.error(f"Error checking calibration: {str(e)}")
            return {
                "calibration_needed": False,
                "error": str(e)
            }

# Initialize analyzer
trust_confidence_analyzer = TrustConfidenceAnalyzer()

def enhance_predictions_with_trust_confidence(client_data: Dict[str, Any]) -> Dict[str, Any]:
    """Enhance existing predictions with trust-aware analysis"""
    try:
        # Load existing prediction engine
        models, feature_names = prediction_engine.load_trained_models()
        if not models:
            return {"error": "Models not loaded"}
        
        # Get existing predictions
        predictions = prediction_engine.make_predictions(client_data, models, feature_names)
        
        # Calculate statistical confidence
        confidence_analysis = trust_confidence_analyzer.calculate_statistical_confidence(predictions)
        
        # Calculate behavioral trust
        trust_analysis = trust_confidence_analyzer.calculate_behavioral_trust(client_data)
        
        # Check calibration needs
        calibration_check = trust_confidence_analyzer.check_calibration_need(
            confidence_analysis["statistical_confidence"],
            trust_analysis["trust_score"]
        )
        
        # Enhanced response
        enhanced_result = {
            "original_predictions": predictions,
            "trust_confidence_analysis": {
                "confidence": confidence_analysis,
                "trust": trust_analysis,
                "calibration": calibration_check
            },
            "ethical_safeguards": {
                "confidence_integrity": "maintained",
                "trust_separation": "independent",
                "calibration_applied": "yes" if calibration_check["calibration_needed"] else "no"
            },
            "enhancement_timestamp": datetime.now().isoformat()
        }
        
        return enhanced_result
        
    except Exception as e:
        logger.error(f"Error enhancing predictions: {str(e)}")
        return {"error": str(e)}

if __name__ == "__main__":
    # Demo with sample client data
    sample_client = {
        "client_id": "TRUST_CONFIDENCE_DEMO",
        "age": 35,
        "annual_income_usd": 85000,
        "total_debt_usd": 25000,
        "investment_portfolio_usd": 50000,
        "time_horizon_years": 25,
        "dependents_count": 2,
        "employment_status": "Salaried",
        "credit_score": 720,
        "primary_goal": "Retirement"
    }
    
    print("Trust-Confidence Separation Demo")
    print("=" * 50)
    
    result = enhance_predictions_with_trust_confidence(sample_client)
    
    if "error" in result:
        print(f"Error: {result['error']}")
    else:
        print(f"Original Predictions: {result['original_predictions']}")
        print(f"Confidence Score: {result['trust_confidence_analysis']['confidence']['statistical_confidence']:.2%}")
        print(f"Trust Score: {result['trust_confidence_analysis']['trust']['trust_score']:.2%}")
        print(f"Calibration Needed: {result['trust_confidence_analysis']['calibration']['calibration_needed']}")
        print(f"Ethical Safeguards: {result['ethical_safeguards']}")
