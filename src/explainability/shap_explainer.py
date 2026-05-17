"""
SHAP-based explainability module for financial advisory predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import shap
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import io
import base64

from ..utils.config import config
from ..utils.logging import app_logger
from ..utils.exceptions import ExplainabilityError


class SHAPExplainer:
    """SHAP-based explainer for model predictions."""
    
    def __init__(self):
        self.explainers = {}
        self.background_data = None
        self.feature_names = []
        
        app_logger.info("SHAP Explainer initialized")
    
    def setup_explainer(self, model: Any, X_background: np.ndarray, feature_names: List[str]) -> None:
        """Setup SHAP explainer with a trained model."""
        try:
            self.feature_names = feature_names
            self.background_data = X_background
            
            # Choose explainer type based on model
            if isinstance(model, RandomForestRegressor):
                # Use TreeExplainer for tree-based models
                self.explainers['tree'] = shap.TreeExplainer(model)
            else:
                # Use KernelExplainer as fallback
                self.explainers['kernel'] = shap.KernelExplainer(
                    model.predict, 
                    shap.sample(X_background, 100)  # Sample for performance
                )
            
            app_logger.info(f"SHAP explainer setup complete for {type(model).__name__}")
            
        except Exception as e:
            raise ExplainabilityError(f"Failed to setup SHAP explainer: {str(e)}")
    
    def explain_predictions(self, X: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        """Generate SHAP explanations for predictions."""
        try:
            if not self.explainers:
                raise ExplainabilityError("No explainer has been setup")
            
            explanations = {}
            
            # Get the primary explainer
            explainer = list(self.explainers.values())[0]
            
            # Calculate SHAP values
            shap_values = explainer.shap_values(X)
            
            # Handle single instance vs batch
            if len(X.shape) == 1:
                X = X.reshape(1, -1)
                shap_values = shap_values.reshape(1, -1)
            
            # Generate explanations for each instance
            for i in range(len(X)):
                instance_explanation = self._generate_instance_explanation(
                    X[i], shap_values[i], feature_names
                )
                explanations[f"instance_{i}"] = instance_explanation
            
            # Generate global explanations
            global_explanation = self._generate_global_explanation(
                X, shap_values, feature_names
            )
            explanations['global'] = global_explanation
            
            app_logger.info(f"Generated SHAP explanations for {len(X)} instances")
            
            return explanations
            
        except Exception as e:
            raise ExplainabilityError(f"Failed to generate SHAP explanations: {str(e)}")
    
    def _generate_instance_explanation(self, X_instance: np.ndarray, shap_values_instance: np.ndarray, 
                                     feature_names: List[str]) -> Dict[str, Any]:
        """Generate explanation for a single instance."""
        # Get top positive and negative contributors
        feature_contributions = {}
        
        for i, (name, value, shap_val) in enumerate(zip(feature_names, X_instance, shap_values_instance)):
            feature_contributions[name] = {
                'value': float(value),
                'shap_value': float(shap_val),
                'impact': 'positive' if shap_val > 0 else 'negative'
            }
        
        # Sort by absolute SHAP value
        sorted_features = sorted(
            feature_contributions.items(),
            key=lambda x: abs(x[1]['shap_value']),
            reverse=True
        )
        
        # Get top contributors
        top_positive = [item for item in sorted_features if item[1]['impact'] == 'positive'][:5]
        top_negative = [item for item in sorted_features if item[1]['impact'] == 'negative'][:5]
        
        # Calculate base value and prediction
        base_value = float(np.mean(shap_values_instance))  # Simplified
        prediction_value = base_value + float(np.sum(shap_values_instance))
        
        return {
            'base_value': base_value,
            'prediction_value': prediction_value,
            'feature_contributions': feature_contributions,
            'top_positive_contributors': top_positive,
            'top_negative_contributors': top_negative,
            'total_positive_impact': float(sum(shap_val for shap_val in shap_values_instance if shap_val > 0)),
            'total_negative_impact': float(sum(shap_val for shap_val in shap_values_instance if shap_val < 0))
        }
    
    def _generate_global_explanation(self, X: np.ndarray, shap_values: np.ndarray, 
                                  feature_names: List[str]) -> Dict[str, Any]:
        """Generate global feature importance explanations."""
        # Calculate mean absolute SHAP values for each feature
        mean_shap_values = np.mean(np.abs(shap_values), axis=0)
        
        # Create feature importance ranking
        feature_importance = {}
        for i, name in enumerate(feature_names):
            if i < len(mean_shap_values):
                feature_importance[name] = float(mean_shap_values[i])
        
        # Sort by importance
        sorted_importance = sorted(
            feature_importance.items(),
            key=lambda x: x[1],
            reverse=True
        )
        
        return {
            'feature_importance': feature_importance,
            'top_features': sorted_importance[:10],
            'mean_shap_values': mean_shap_values.tolist()
        }
    
    def generate_waterfall_plot(self, X_instance: np.ndarray, shap_values_instance: np.ndarray, 
                              feature_names: List[str]) -> str:
        """Generate waterfall plot as base64 string."""
        try:
            # Create waterfall plot
            plt.figure(figsize=(10, 6))
            shap.waterfall_plot(
                shap.Explanation(values=shap_values_instance, 
                               base_values=np.mean(shap_values_instance),
                               feature_names=feature_names)
            )
            
            # Convert to base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight')
            buffer.seek(0)
            plot_data = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            return plot_data
            
        except Exception as e:
            app_logger.error(f"Failed to generate waterfall plot: {str(e)}")
            return ""
    
    def generate_force_plot(self, X_instance: np.ndarray, shap_values_instance: np.ndarray, 
                          feature_names: List[str]) -> str:
        """Generate force plot as base64 string."""
        try:
            # Create force plot
            shap.force_plot(
                base_value=np.mean(shap_values_instance),
                shap_values=shap_values_instance,
                feature_names=feature_names,
                matplotlib=False,
                show=False
            )
            
            # Convert to base64 (simplified - in production use proper HTML handling)
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight')
            buffer.seek(0)
            plot_data = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            return plot_data
            
        except Exception as e:
            app_logger.error(f"Failed to generate force plot: {str(e)}")
            return ""
    
    def explain_feature_interactions(self, X: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        """Explain feature interactions using SHAP interaction values."""
        try:
            if not self.explainers:
                raise ExplainabilityError("No explainer has been setup")
            
            explainer = list(self.explainers.values())[0]
            
            # Calculate SHAP interaction values (computationally expensive)
            # Use a subset of data for performance
            X_subset = X[:min(10, len(X))]
            shap_interaction_values = explainer.shap_interaction_values(X_subset)
            
            # Calculate mean interaction values
            mean_interactions = np.mean(np.abs(shap_interaction_values), axis=0)
            
            # Get top interactions
            interactions = {}
            for i in range(len(feature_names)):
                for j in range(i+1, len(feature_names)):
                    if i < len(mean_interactions) and j < len(mean_interactions[i]):
                        interaction_strength = float(mean_interactions[i][j])
                        if interaction_strength > 0.01:  # Threshold for significance
                            interactions[f"{feature_names[i]} x {feature_names[j]}"] = interaction_strength
            
            # Sort by interaction strength
            sorted_interactions = sorted(
                interactions.items(),
                key=lambda x: x[1],
                reverse=True
            )
            
            return {
                'top_interactions': sorted_interactions[:10],
                'interaction_matrix': mean_interactions.tolist() if len(mean_interactions) > 0 else []
            }
            
        except Exception as e:
            app_logger.error(f"Failed to calculate feature interactions: {str(e)}")
            return {'top_interactions': [], 'interaction_matrix': []}
    
    def generate_summary_plot(self, X: np.ndarray, shap_values: np.ndarray, 
                            feature_names: List[str]) -> str:
        """Generate summary plot as base64 string."""
        try:
            # Create summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(shap_values, X, feature_names=feature_names, show=False)
            
            # Convert to base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight')
            buffer.seek(0)
            plot_data = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            return plot_data
            
        except Exception as e:
            app_logger.error(f"Failed to generate summary plot: {str(e)}")
            return ""
    
    def get_explanation_summary(self, explanations: Dict[str, Any]) -> str:
        """Generate natural language summary of explanations."""
        try:
            if 'global' not in explanations:
                return "No global explanations available."
            
            global_exp = explanations['global']
            top_features = global_exp.get('top_features', [])[:5]
            
            summary = "The model's predictions are primarily driven by:\n"
            
            for i, (feature, importance) in enumerate(top_features, 1):
                summary += f"{i}. {feature} (importance: {importance:.4f})\n"
            
            # Add instance-specific insights if available
            instance_keys = [k for k in explanations.keys() if k.startswith('instance_')]
            if instance_keys:
                instance_exp = explanations[instance_keys[0]]
                top_positive = instance_exp.get('top_positive_contributors', [])[:3]
                top_negative = instance_exp.get('top_negative_contributors', [])[:3]
                
                summary += "\nFor this specific client:\n"
                summary += "Factors increasing the prediction:\n"
                for feature, details in top_positive:
                    summary += f"- {feature}: +{details['shap_value']:.3f}\n"
                
                summary += "Factors decreasing the prediction:\n"
                for feature, details in top_negative:
                    summary += f"- {feature}: {details['shap_value']:.3f}\n"
            
            return summary
            
        except Exception as e:
            app_logger.error(f"Failed to generate explanation summary: {str(e)}")
            return "Failed to generate explanation summary."
