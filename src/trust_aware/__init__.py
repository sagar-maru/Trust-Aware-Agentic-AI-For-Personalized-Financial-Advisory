"""
Trust-Aware Financial Advisor Module
Enhances existing prediction engine with ethical AI capabilities.
"""

__version__ = "1.0.0"
__title__ = "Trust-Aware Financial Advisor"

from .trust_confidence_separation import enhance_predictions_with_trust_confidence
from .market_data_integration import get_enhanced_market_data
from .dialogue_management import dialogue_manager
from .explainability_integration import get_model_explainability
from .openai_recommendations import get_ai_enhanced_recommendations

__all__ = [
    "enhance_predictions_with_trust_confidence",
    "get_enhanced_market_data", 
    "dialogue_manager",
    "get_model_explainability",
    "get_ai_enhanced_recommendations"
]
