"""
Prediction models for risk tolerance, trust, and user satisfaction.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from pathlib import Path

from ..utils.config import config
from ..utils.logging import app_logger
from ..utils.exceptions import ModelPredictionError


class PredictionModels:
    """Ensemble prediction models for financial advisory."""
    
    def __init__(self, model_path: str = "models"):
        self.model_path = Path(model_path)
        self.model_path.mkdir(exist_ok=True)
        
        # Initialize models
        self.models = {}
        self.ensemble_models = {}
        self.is_trained = False
        
        # Target variables
        self.targets = ['risk_tolerance_1_10', 'trust_in_institutions_1_10', 'user_satisfaction_1_5']
        
        app_logger.info("Prediction models initialized")
    
    def train_models(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Dict[str, float]]:
        """Train prediction models for all targets."""
        if X.shape[0] != y.shape[0]:
            raise ModelPredictionError("X and y must have the same number of samples")
        
        results = {}
        
        for i, target in enumerate(self.targets):
            app_logger.info(f"Training models for {target}")
            
            # Extract target column
            y_target = y[:, i] if y.ndim > 1 else y
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y_target, test_size=0.2, random_state=42
            )
            
            # Train individual models
            models = self._train_individual_models(X_train, y_train)
            
            # Create ensemble
            ensemble = self._create_ensemble(models, X_train, y_train)
            
            # Evaluate models
            model_results = self._evaluate_models(models, ensemble, X_test, y_test)
            
            # Store models
            self.models[target] = models
            self.ensemble_models[target] = ensemble
            
            results[target] = model_results
            
            # Save models
            self._save_models(target, models, ensemble)
        
        self.is_trained = True
        app_logger.info("All prediction models trained successfully")
        
        return results
    
    def _train_individual_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """Train individual models for ensemble."""
        models = {}
        
        # Random Forest
        rf = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        )
        rf.fit(X_train, y_train)
        models['random_forest'] = rf
        
        # Gradient Boosting
        gb = GradientBoostingRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        gb.fit(X_train, y_train)
        models['gradient_boosting'] = gb
        
        # Neural Network
        nn = MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation='relu',
            alpha=0.001,
            max_iter=1000,
            random_state=42
        )
        nn.fit(X_train, y_train)
        models['neural_network'] = nn
        
        return models
    
    def _create_ensemble(self, models: Dict[str, Any], X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """Create ensemble model."""
        # Simple weighted ensemble based on cross-validation scores
        cv_scores = {}
        
        for name, model in models.items():
            scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')
            cv_scores[name] = scores.mean()
        
        # Calculate weights
        total_score = sum(cv_scores.values())
        weights = {name: score/total_score for name, score in cv_scores.items()}
        
        ensemble = {
            'models': models,
            'weights': weights,
            'cv_scores': cv_scores
        }
        
        return ensemble
    
    def _evaluate_models(self, models: Dict[str, Any], ensemble: Dict[str, Any], 
                        X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model performance."""
        results = {}
        
        # Evaluate individual models
        for name, model in models.items():
            y_pred = model.predict(X_test)
            results[f"{name}_r2"] = r2_score(y_test, y_pred)
            results[f"{name}_mae"] = mean_absolute_error(y_test, y_pred)
            results[f"{name}_rmse"] = np.sqrt(mean_squared_error(y_test, y_pred))
        
        # Evaluate ensemble
        y_pred_ensemble = self._ensemble_predict(ensemble, X_test)
        results['ensemble_r2'] = r2_score(y_test, y_pred_ensemble)
        results['ensemble_mae'] = mean_absolute_error(y_test, y_pred_ensemble)
        results['ensemble_rmse'] = np.sqrt(mean_squared_error(y_test, y_pred_ensemble))
        
        return results
    
    def _ensemble_predict(self, ensemble: Dict[str, Any], X: np.ndarray) -> np.ndarray:
        """Make ensemble prediction."""
        models = ensemble['models']
        weights = ensemble['weights']
        
        predictions = []
        for name, model in models.items():
            pred = model.predict(X)
            predictions.append(pred * weights[name])
        
        return np.sum(predictions, axis=0)
    
    def predict_all(self, X: np.ndarray) -> Dict[str, float]:
        """Make predictions for all targets."""
        if not self.is_trained:
            raise ModelPredictionError("Models must be trained before making predictions")
        
        predictions = {}
        
        for target in self.targets:
            ensemble = self.ensemble_models.get(target)
            if ensemble is None:
                raise ModelPredictionError(f"No model found for target: {target}")
            
            pred = self._ensemble_predict(ensemble, X)
            predictions[target.replace('_1_10', '').replace('_1_5', '')] = float(pred[0])
        
        return predictions
    
    def estimate_uncertainty(self, X: np.ndarray) -> Dict[str, float]:
        """Estimate prediction uncertainty using model disagreement."""
        if not self.is_trained:
            raise ModelPredictionError("Models must be trained before estimating uncertainty")
        
        uncertainty = {}
        
        for target in self.targets:
            ensemble = self.ensemble_models.get(target)
            if ensemble is None:
                continue
            
            models = ensemble['models']
            
            # Get predictions from all models
            model_predictions = []
            for name, model in models.items():
                pred = model.predict(X)
                model_predictions.append(pred[0])
            
            # Calculate uncertainty as standard deviation of predictions
            uncertainty_values = np.std(model_predictions)
            uncertainty[target.replace('_1_10', '').replace('_1_5', '')] = float(uncertainty_values)
        
        return uncertainty
    
    def _save_models(self, target: str, models: Dict[str, Any], ensemble: Dict[str, Any]) -> None:
        """Save trained models."""
        # Save individual models
        for name, model in models.items():
            model_file = self.model_path / f"{target}_{name}.pkl"
            joblib.dump(model, model_file)
        
        # Save ensemble
        ensemble_file = self.model_path / f"{target}_ensemble.pkl"
        joblib.dump(ensemble, ensemble_file)
        
        app_logger.info(f"Models saved for {target}")
    
    def load_models(self) -> None:
        """Load pre-trained models."""
        for target in self.targets:
            # Load individual models
            models = {}
            for model_name in ['random_forest', 'gradient_boosting', 'neural_network']:
                model_file = self.model_path / f"{target}_{model_name}.pkl"
                if model_file.exists():
                    models[model_name] = joblib.load(model_file)
            
            # Load ensemble
            ensemble_file = self.model_path / f"{target}_ensemble.pkl"
            if ensemble_file.exists():
                ensemble = joblib.load(ensemble_file)
                self.models[target] = models
                self.ensemble_models[target] = ensemble
        
        if self.models:
            self.is_trained = True
            app_logger.info("Models loaded successfully")
        else:
            app_logger.warning("No pre-trained models found")
    
    def get_feature_importance(self, target: str, feature_names: List[str]) -> Dict[str, float]:
        """Get feature importance for a target."""
        if target not in self.ensemble_models:
            raise ModelPredictionError(f"No model found for target: {target}")
        
        ensemble = self.ensemble_models[target]
        models = ensemble['models']
        weights = ensemble['weights']
        
        # Get feature importance from Random Forest (most interpretable)
        rf_model = models.get('random_forest')
        if rf_model is None:
            raise ModelPredictionError("Random Forest model not available for feature importance")
        
        importances = rf_model.feature_importances_
        
        # Create importance dictionary
        importance_dict = {}
        for i, importance in enumerate(importances):
            if i < len(feature_names):
                importance_dict[feature_names[i]] = float(importance)
        
        return importance_dict
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about trained models."""
        if not self.is_trained:
            return {"status": "not_trained"}
        
        info = {
            "status": "trained",
            "targets": self.targets,
            "models_per_target": {}
        }
        
        for target in self.targets:
            if target in self.ensemble_models:
                ensemble = self.ensemble_models[target]
                info["models_per_target"][target] = {
                    "individual_models": list(ensemble['models'].keys()),
                    "weights": ensemble['weights'],
                    "cv_scores": ensemble['cv_scores']
                }
        
        return info
