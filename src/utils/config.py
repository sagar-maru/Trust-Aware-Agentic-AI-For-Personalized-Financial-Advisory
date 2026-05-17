"""
Configuration management for the Trust-Aware Financial Advisor system.
"""

import os
import yaml
from typing import Dict, Any, Optional
from pathlib import Path
from pydantic_settings import BaseSettings
from pydantic import Field


class BaseConfig(BaseSettings):
    """Base configuration class."""
    
    # Project settings
    PROJECT_NAME: str = "Trust-Aware Financial Advisor"
    VERSION: str = "1.0.0"
    DEBUG: bool = Field(default=False, env="DEBUG")
    
    # Data settings
    DATA_PATH: str = Field(default="data", env="DATA_PATH")
    MODEL_PATH: str = Field(default="models", env="MODEL_PATH")
    
    # API settings
    API_HOST: str = Field(default="0.0.0.0", env="API_HOST")
    API_PORT: int = Field(default=8000, env="API_PORT")
    
    # OpenAI settings
    OPENAI_API_KEY: str = Field(..., env="OPENAI_API_KEY")
    OPENAI_MODEL: str = Field(default="gpt-4o-mini", env="OPENAI_MODEL")
    
    # Redis settings
    REDIS_URL: str = Field(default="redis://localhost:6379", env="REDIS_URL")
    
    # Logging
    LOG_LEVEL: str = Field(default="INFO", env="LOG_LEVEL")
    
    class Config:
        env_file = ".env"
        case_sensitive = True
        extra = "ignore"  # Allow extra fields


class ModelConfig:
    """Model configuration settings."""
    
    # Prediction models
    RISK_TOLERANCE_MODEL = {
        "type": "ensemble",
        "models": ["random_forest", "xgboost", "neural_network"],
        "hyperparameters": {
            "random_forest": {
                "n_estimators": 100,
                "max_depth": 10,
                "random_state": 42
            },
            "xgboost": {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1
            },
            "neural_network": {
                "hidden_layers": [128, 64, 32],
                "activation": "relu",
                "dropout": 0.2
            }
        }
    }
    
    TRUST_MODEL = {
        "type": "bayesian_neural_network",
        "hidden_layers": [64, 32, 16],
        "activation": "relu",
        "dropout": 0.1,
        "prior_std": 1.0
    }
    
    SATISFACTION_MODEL = {
        "type": "gradient_boosting",
        "n_estimators": 200,
        "max_depth": 8,
        "learning_rate": 0.05
    }
    
    # Uncertainty settings
    UNCERTAINTY_CONFIG = {
        "method": "bayesian_deep_ensemble",
        "n_estimators": 5,
        "dropout_rate": 0.1,
        "temperature": 2.0
    }
    
    # Explainability settings
    EXPLAINABILITY_CONFIG = {
        "shap": {
            "algorithm": "tree",
            "nsamples": 100
        },
        "lime": {
            "feature_selection": "auto",
            "discretize_continuous": True
        },
        "counterfactual": {
            "method": "knn",
            "k": 10
        }
    }


class RiskValidationConfig:
    """Risk validation configuration."""
    
    RISK_THRESHOLDS = {
        "conservative": {"min_score": 1, "max_score": 3},
        "moderate": {"min_score": 4, "max_score": 6},
        "aggressive": {"min_score": 7, "max_score": 10}
    }
    
    COMPLIANCE_RULES = {
        "max_portfolio_volatility": 0.15,
        "min_emergency_fund_months": 3,
        "max_debt_to_income_ratio": 0.4,
        "min_credit_score": 600
    }
    
    FAIRNESS_THRESHOLDS = {
        "demographic_parity": 0.1,
        "equal_opportunity": 0.1,
        "overall_accuracy_equality": 0.05
    }


class ReasoningConfig:
    """Iterative reasoning configuration."""
    
    MAX_REASONING_STEPS = 10
    CONFIDENCE_THRESHOLD = 0.7
    FEEDBACK_INTEGRATION_RATE = 0.1
    
    DECISION_CHAINS = {
        "risk_assessment": [
            "analyze_financial_profile",
            "evaluate_risk_tolerance",
            "validate_alignment",
            "generate_recommendations"
        ],
        "portfolio_optimization": [
            "assess_current_portfolio",
            "identify_goals",
            "optimize_allocation",
            "validate_suitability"
        ]
    }


class ConfigManager:
    """Configuration manager for the application."""
    
    def __init__(self, config_path: Optional[str] = None):
        self.base_config = BaseConfig()
        self.model_config = ModelConfig()
        self.risk_config = RiskValidationConfig()
        self.reasoning_config = ReasoningConfig()
        
        if config_path:
            self.load_yaml_config(config_path)
    
    def load_yaml_config(self, config_path: str) -> None:
        """Load configuration from YAML file."""
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_file, 'r') as f:
            yaml_config = yaml.safe_load(f)
        
        # Update configurations
        if 'model' in yaml_config:
            self._update_config(self.model_config, yaml_config['model'])
        
        if 'risk_validation' in yaml_config:
            self._update_config(self.risk_config, yaml_config['risk_validation'])
        
        if 'reasoning' in yaml_config:
            self._update_config(self.reasoning_config, yaml_config['reasoning'])
    
    def _update_config(self, config_obj: Any, updates: Dict[str, Any]) -> None:
        """Update configuration object with new values."""
        for key, value in updates.items():
            if hasattr(config_obj, key):
                setattr(config_obj, key, value)
    
    @property
    def all_configs(self) -> Dict[str, Any]:
        """Get all configurations as a dictionary."""
        return {
            "base": self.base_config.dict(),
            "model": self.model_config.__dict__,
            "risk_validation": self.risk_config.__dict__,
            "reasoning": self.reasoning_config.__dict__
        }


# Global configuration instance
config = ConfigManager()
