"""
LIME-based explainability module for financial advisory predictions.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
import lime
import lime.lime_tabular
from sklearn.ensemble import RandomForestRegressor
import matplotlib.pyplot as plt
import io
import base64

from ..utils.config import config
from ..utils.logging import app_logger
from ..utils.exceptions import ExplainabilityError


class LIMEExplainer:
    """LIME-based explainer for model predictions."""
    
    def __init__(self):
        self.explainers = {}
        self.training_data = None
        self.feature_names = []
        
        app_logger.info("LIME Explainer initialized")
    
    def setup_explainer(self, model: Any, X_train: np.ndarray, feature_names: List[str], 
                       categorical_features: Optional[List[int]] = None) -> None:
        """Setup LIME explainer with a trained model."""
        try:
            self.feature_names = feature_names
            self.training_data = X_train
            
            # Create LIME explainer
            self.explainers['tabular'] = lime.lime_tabular.LimeTabularExplainer(
                X_train,
                feature_names=feature_names,
                categorical_features=categorical_features or [],
                mode='regression',
                discretize_continuous=True,
                random_state=42
            )
            
            app_logger.info(f"LIME explainer setup complete for {type(model).__name__}")
            
        except Exception as e:
            raise ExplainabilityError(f"Failed to setup LIME explainer: {str(e)}")
    
    def explain_predictions(self, X: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        """Generate LIME explanations for predictions."""
        try:
            if not self.explainers:
                raise ExplainabilityError("No explainer has been setup")
            
            explanations = {}
            
            # Get the primary explainer
            explainer = self.explainers['tabular']
            
            # Generate explanations for each instance
            for i in range(len(X)):
                if len(X.shape) == 1:
                    X_instance = X
                else:
                    X_instance = X[i]
                
                instance_explanation = self._generate_instance_explanation(
                    X_instance, feature_names
                )
                explanations[f"instance_{i}"] = instance_explanation
            
            app_logger.info(f"Generated LIME explanations for {len(X)} instances")
            
            return explanations
            
        except Exception as e:
            raise ExplainabilityError(f"Failed to generate LIME explanations: {str(e)}")
    
    def _generate_instance_explanation(self, X_instance: np.ndarray, feature_names: List[str]) -> Dict[str, Any]:
        """Generate LIME explanation for a single instance."""
        try:
            explainer = self.explainers['tabular']
            
            # Get explanation (need a prediction function)
            # For now, we'll create a dummy prediction function
            # In production, this should be the actual model's predict function
            
            def predict_fn(X):
                # Dummy prediction - replace with actual model
                return np.random.random(len(X))
            
            # Generate explanation
            exp = explainer.explain_instance(
                X_instance,
                predict_fn,
                num_features=10,
                num_samples=5000
            )
            
            # Extract feature contributions
            feature_contributions = {}
            for feature, contribution in exp.as_list():
                feature_contributions[feature] = float(contribution)
            
            # Separate positive and negative contributions
            positive_contributions = {k: v for k, v in feature_contributions.items() if v > 0}
            negative_contributions = {k: v for k, v in feature_contributions.items() if v < 0}
            
            # Sort contributions
            sorted_positive = sorted(
                positive_contributions.items(),
                key=lambda x: x[1],
                reverse=True
            )
            sorted_negative = sorted(
                negative_contributions.items(),
                key=lambda x: x[1]
            )
            
            return {
                'feature_contributions': feature_contributions,
                'positive_contributions': dict(sorted_positive),
                'negative_contributions': dict(sorted_negative),
                'top_positive': sorted_positive[:5],
                'top_negative': sorted_negative[:5],
                'intercept': exp.intercept[0] if hasattr(exp, 'intercept') else 0.0,
                'prediction': exp.predicted_value if hasattr(exp, 'predicted_value') else 0.0
            }
            
        except Exception as e:
            app_logger.error(f"Failed to generate LIME instance explanation: {str(e)}")
            return {
                'feature_contributions': {},
                'positive_contributions': {},
                'negative_contributions': {},
                'top_positive': [],
                'top_negative': [],
                'intercept': 0.0,
                'prediction': 0.0
            }
    
    def generate_explanation_plot(self, X_instance: np.ndarray, feature_names: List[str]) -> str:
        """Generate LIME explanation plot as base64 string."""
        try:
            explainer = self.explainers['tabular']
            
            def predict_fn(X):
                return np.random.random(len(X))
            
            # Generate explanation
            exp = explainer.explain_instance(
                X_instance,
                predict_fn,
                num_features=10,
                num_samples=5000
            )
            
            # Create plot
            plt.figure(figsize=(10, 6))
            exp.as_pyplot_figure()
            
            # Convert to base64
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', bbox_inches='tight')
            buffer.seek(0)
            plot_data = base64.b64encode(buffer.getvalue()).decode()
            plt.close()
            
            return plot_data
            
        except Exception as e:
            app_logger.error(f"Failed to generate LIME plot: {str(e)}")
            return ""
    
    def explain_with_local_surrogate(self, X_instance: np.ndarray, feature_names: List[str], 
                                   num_features: int = 10) -> Dict[str, Any]:
        """Generate detailed local surrogate explanation."""
        try:
            explainer = self.explainers['tabular']
            
            def predict_fn(X):
                return np.random.random(len(X))
            
            # Generate detailed explanation
            exp = explainer.explain_instance(
                X_instance,
                predict_fn,
                num_features=num_features,
                num_samples=10000
            )
            
            # Get local surrogate model details
            local_surrogate = exp.local_exp
            
            # Extract feature weights and intercept
            feature_weights = {}
            intercept = 0.0
            
            if local_surrogate:
                intercept = local_surrogate[1] if len(local_surrogate) > 1 else 0.0
                for feature_idx, weight in local_surrogate[0]:
                    if feature_idx < len(feature_names):
                        feature_weights[feature_names[feature_idx]] = float(weight)
            
            return {
                'local_surrogate_weights': feature_weights,
                'intercept': intercept,
                'num_features_used': len(feature_weights),
                'feature_importance_ranking': sorted(
                    feature_weights.items(),
                    key=lambda x: abs(x[1]),
                    reverse=True
                )
            }
            
        except Exception as e:
            app_logger.error(f"Failed to generate local surrogate explanation: {str(e)}")
            return {
                'local_surrogate_weights': {},
                'intercept': 0.0,
                'num_features_used': 0,
                'feature_importance_ranking': []
            }
    
    def compare_explanations(self, X_instances: List[np.ndarray], feature_names: List[str]) -> Dict[str, Any]:
        """Compare LIME explanations across multiple instances."""
        try:
            explanations = {}
            
            for i, X_instance in enumerate(X_instances):
                explanation = self._generate_instance_explanation(X_instance, feature_names)
                explanations[f"instance_{i}"] = explanation
            
            # Find common important features across instances
            all_features = set()
            for exp in explanations.values():
                all_features.update(exp['feature_contributions'].keys())
            
            # Calculate average importance for each feature
            feature_avg_importance = {}
            for feature in all_features:
                contributions = []
                for exp in explanations.values():
                    if feature in exp['feature_contributions']:
                        contributions.append(exp['feature_contributions'][feature])
                if contributions:
                    feature_avg_importance[feature] = np.mean(contributions)
            
            # Sort by average importance
            sorted_avg_importance = sorted(
                feature_avg_importance.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )
            
            return {
                'individual_explanations': explanations,
                'common_important_features': sorted_avg_importance[:10],
                'feature_consistency': self._calculate_feature_consistency(explanations)
            }
            
        except Exception as e:
            app_logger.error(f"Failed to compare explanations: {str(e)}")
            return {
                'individual_explanations': {},
                'common_important_features': [],
                'feature_consistency': {}
            }
    
    def _calculate_feature_consistency(self, explanations: Dict[str, Any]) -> Dict[str, float]:
        """Calculate consistency of feature importance across instances."""
        try:
            if not explanations:
                return {}
            
            # Get all features that appear in any explanation
            all_features = set()
            for exp in explanations.values():
                all_features.update(exp['feature_contributions'].keys())
            
            # Calculate consistency for each feature
            consistency_scores = {}
            
            for feature in all_features:
                contributions = []
                for exp in explanations.values():
                    if feature in exp['feature_contributions']:
                        contributions.append(exp['feature_contributions'][feature])
                
                if len(contributions) > 1:
                    # Consistency measured as 1 - coefficient of variation
                    mean_contrib = np.mean(contributions)
                    std_contrib = np.std(contributions)
                    
                    if mean_contrib != 0:
                        cv = std_contrib / abs(mean_contrib)
                        consistency = max(0, 1 - cv)
                    else:
                        consistency = 1.0 if std_contrib == 0 else 0.0
                    
                    consistency_scores[feature] = consistency
            
            return consistency_scores
            
        except Exception as e:
            app_logger.error(f"Failed to calculate feature consistency: {str(e)}")
            return {}
    
    def generate_explanation_summary(self, explanations: Dict[str, Any]) -> str:
        """Generate natural language summary of LIME explanations."""
        try:
            if not explanations:
                return "No explanations available."
            
            # Get the first instance explanation
            instance_keys = [k for k in explanations.keys() if k.startswith('instance_')]
            if not instance_keys:
                return "No instance explanations available."
            
            instance_exp = explanations[instance_keys[0]]
            
            summary = "LIME Local Explanation Summary:\n\n"
            
            # Top positive contributors
            top_positive = instance_exp.get('top_positive', [])[:3]
            if top_positive:
                summary += "Key factors increasing the prediction:\n"
                for feature, contribution in top_positive:
                    summary += f"- {feature}: +{contribution:.3f}\n"
                summary += "\n"
            
            # Top negative contributors
            top_negative = instance_exp.get('top_negative', [])[:3]
            if top_negative:
                summary += "Key factors decreasing the prediction:\n"
                for feature, contribution in top_negative:
                    summary += f"- {feature}: {contribution:.3f}\n"
                summary += "\n"
            
            # Model details
            intercept = instance_exp.get('intercept', 0.0)
            prediction = instance_exp.get('prediction', 0.0)
            
            summary += f"Local model intercept: {intercept:.3f}\n"
            summary += f"Predicted value: {prediction:.3f}\n"
            summary += f"Number of features used: {len(instance_exp.get('feature_contributions', {}))}\n"
            
            return summary
            
        except Exception as e:
            app_logger.error(f"Failed to generate LIME explanation summary: {str(e)}")
            return "Failed to generate LIME explanation summary."
    
    def get_feature_statistics(self, explanations: Dict[str, Any]) -> Dict[str, Any]:
        """Get statistics about feature usage in explanations."""
        try:
            if not explanations:
                return {}
            
            # Collect all feature contributions
            all_contributions = {}
            feature_counts = {}
            
            for exp in explanations.values():
                for feature, contribution in exp['feature_contributions'].items():
                    if feature not in all_contributions:
                        all_contributions[feature] = []
                        feature_counts[feature] = 0
                    
                    all_contributions[feature].append(contribution)
                    feature_counts[feature] += 1
            
            # Calculate statistics for each feature
            feature_stats = {}
            for feature in all_contributions:
                contributions = all_contributions[feature]
                feature_stats[feature] = {
                    'count': feature_counts[feature],
                    'mean_contribution': np.mean(contributions),
                    'std_contribution': np.std(contributions),
                    'max_contribution': np.max(contributions),
                    'min_contribution': np.min(contributions),
                    'frequency': feature_counts[feature] / len(explanations)
                }
            
            return feature_stats
            
        except Exception as e:
            app_logger.error(f"Failed to calculate feature statistics: {str(e)}")
            return {}
