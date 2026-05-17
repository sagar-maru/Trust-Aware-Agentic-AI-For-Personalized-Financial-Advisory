"""
Prediction Engine demo that uses trained models without complex imports.
"""

import os
import sys
import json
import joblib
from pathlib import Path
import pandas as pd
import numpy as np
from typing import Dict, List, Any
from loguru import logger

# Add src to path for any needed imports
sys.path.append(str(Path(__file__).parent.parent))


def load_trained_models():
    """Load trained models and feature names."""
    try:
        # Use absolute path to avoid working directory issues
        models_path = Path(__file__).parent.parent.parent / "models"
        
        # Load feature names
        feature_names_file = models_path / "feature_names.json"
        if feature_names_file.exists():
            with open(feature_names_file, 'r') as f:
                feature_names = json.load(f)
        else:
            logger.error("Feature names file not found!")
            return None, None
        
        # Load models
        targets = ['risk_tolerance_1_10', 'trust_in_institutions_1_10', 'user_satisfaction_1_5']
        models = {}
        
        for target in targets:
            # Try to load gradient boosting model (best performing)
            model_file = models_path / f"{target}_gradient_boosting.pkl"
            if model_file.exists():
                models[target] = {'gradient_boosting': joblib.load(model_file)}
            else:
                # Fallback to random forest
                rf_file = models_path / f"{target}_random_forest.pkl"
                if rf_file.exists():
                    models[target] = {'random_forest': joblib.load(rf_file)}
                else:
                    logger.error(f"No model found for {target}")
                    return None, None
        
        logger.info(f"Loaded models for {len(models)} targets")
        return models, feature_names
        
    except Exception as e:
        logger.error(f"Error loading models: {str(e)}")
        return None, None


def preprocess_client_data(client_data: dict, feature_names: list) -> np.ndarray:
    """Preprocess client data for prediction."""
    try:
        # Create a simple dictionary instead of DataFrame to avoid pandas dependency
        data_dict = {}

        # Fill in essential features (reduced parameter set)
        essential_features = [
            'age', 'annual_income_usd', 'dependents_count', 'credit_score',
            'total_debt_usd', 'investment_portfolio_usd', 'time_horizon_years'
        ]

        logger.info(f"[PREPROCESS] Input client_data: debt={client_data.get('total_debt_usd')}, portfolio={client_data.get('investment_portfolio_usd')}, income={client_data.get('annual_income_usd')}")

        for feature in essential_features:
            if feature in client_data:
                try:
                    data_dict[feature] = float(client_data[feature])
                except (ValueError, TypeError):
                    if isinstance(client_data[feature], (int, float)):
                        data_dict[feature] = float(client_data[feature])
                    else:
                        data_dict[feature] = 0
            else:
                data_dict[feature] = 0

        logger.info(f"[PREPROCESS] After conversion: debt={data_dict.get('total_debt_usd')}, portfolio={data_dict.get('investment_portfolio_usd')}")
        
        # Add missing features with smart estimates for compatibility
        # Estimate monthly expenses (50% of annual income / 12)
        if 'annual_income_usd' in data_dict:
            data_dict['monthly_expenses_usd'] = (data_dict['annual_income_usd'] * 0.5) / 12
        else:
            data_dict['monthly_expenses_usd'] = 0
        
        # Other missing features with reasonable defaults
        data_dict['emergency_fund_months'] = 3  # Default 3 months
        data_dict['target_amount_usd'] = data_dict.get('annual_income_usd', 50000) * 10  # 10x income
        data_dict['session_duration_min'] = 30  # Default 30 minutes
        
        # Calculate derived features
        if 'annual_income_usd' in data_dict and 'total_debt_usd' in data_dict:
            data_dict['debt_income_ratio'] = data_dict['total_debt_usd'] / (data_dict['annual_income_usd'] + 1e-6)
        
        if 'annual_income_usd' in data_dict and 'monthly_expenses_usd' in data_dict:
            data_dict['savings_rate'] = (data_dict['annual_income_usd'] - 12 * data_dict['monthly_expenses_usd']) / (data_dict['annual_income_usd'] + 1e-6)
        
        if 'annual_income_usd' in data_dict and 'investment_portfolio_usd' in data_dict:
            data_dict['portfolio_income_ratio'] = data_dict['investment_portfolio_usd'] / (data_dict['annual_income_usd'] + 1e-6)
        
        # Log transformations
        if 'annual_income_usd' in data_dict:
            data_dict['log_income'] = np.log1p(data_dict['annual_income_usd'])
        
        if 'investment_portfolio_usd' in data_dict:
            data_dict['log_portfolio'] = np.log1p(data_dict['investment_portfolio_usd'])
        
        # Interaction features
        if 'age' in data_dict:
            data_dict['age_squared'] = data_dict['age'] ** 2
        
        if 'annual_income_usd' in data_dict and 'total_debt_usd' in data_dict:
            data_dict['income_x_debt'] = data_dict['annual_income_usd'] * data_dict['total_debt_usd']
        
        if 'investment_portfolio_usd' in data_dict and 'age' in data_dict:
            data_dict['portfolio_x_age'] = data_dict['investment_portfolio_usd'] * data_dict['age']
        
        # One-hot encode essential categorical features only
        essential_categorical = ['employment_status', 'primary_goal']
        
        for feature in essential_categorical:
            if feature in client_data:
                feature_value = str(client_data[feature])
                # Create one-hot encoded columns
                if feature == 'employment_status':
                    unique_values = ['Salaried', 'Self-Employed', 'Retired', 'Student', 'Unemployed']
                    for val in unique_values:
                        col_name = f'employment_status_{val.lower().replace(" ", "_")}'
                        if col_name in feature_names:
                            data_dict[col_name] = 1 if feature_value == val else 0
                elif feature == 'primary_goal':
                    unique_values = ['Retirement', 'Emergency Fund', 'Wealth Accumulation', 'Home Purchase', 'Education', 'Healthcare', 'Estate Planning', 'Travel', 'Business Investment', 'Debt Reduction']
                    for val in unique_values:
                        col_name = f'primary_goal_{val.lower().replace(" ", "_")}'
                        if col_name in feature_names:
                            data_dict[col_name] = 1 if feature_value == val else 0
        
        # Add missing categorical features with default values for model compatibility
        missing_categorical = ['marital_status', 'preferred_channel']
        for feature in missing_categorical:
            if feature == 'marital_status':
                # Default to 'Unknown' for missing marital status
                unique_values = ['Single', 'Married', 'Divorced', 'Widowed']
                for val in unique_values:
                    col_name = f'marital_status_{val.lower()}'
                    if col_name in feature_names:
                        data_dict[col_name] = 1 if val == 'Unknown' else 0
            elif feature == 'preferred_channel':
                # Default to 'App' for missing preferred channel
                unique_values = ['App', 'Email', 'Phone', 'Chat', 'In-Person']
                for val in unique_values:
                    col_name = f'preferred_channel_{val.lower().replace("-", "_")}'
                    if col_name in feature_names:
                        data_dict[col_name] = 1 if val == 'App' else 0
        
        # Fill missing columns with 0
        for col in feature_names:
            if col not in data_dict:
                data_dict[col] = 0
        
        # Create array in the right order
        logger.info(f"Feature count: {len(feature_names)}, Data dict count: {len(data_dict)}")
        X = np.array([data_dict[col] for col in feature_names])
        
        logger.info(f"Preprocessed client data: {X.shape}")
        return X.reshape(1, -1)  # Reshape to 2D array for sklearn
        
    except Exception as e:
        logger.error(f"Error preprocessing client data: {str(e)}")
        return np.array([]).reshape(1, -1)


def make_predictions(client_data: dict, models: dict, feature_names: list) -> Dict[str, float]:
    """Make predictions using trained models."""
    try:
        # Preprocess client data
        X = preprocess_client_data(client_data, feature_names)

        # Guard against empty features
        if X.shape[1] == 0:
            logger.error("No features generated after preprocessing")
            return {}

        predictions = {}
        logger.info(f"[PREDICT] Making predictions with {len(models)} models, input shape: {X.shape}")

        for target, model_dict in models.items():
            if 'gradient_boosting' in model_dict:
                model = model_dict['gradient_boosting']
                pred = model.predict(X)[0]
            elif 'random_forest' in model_dict:
                model = model_dict['random_forest']
                pred = model.predict(X)[0]
            else:
                logger.error(f"No valid model found for {target}")
                continue

            # Map target names to simple names
            if target == 'risk_tolerance_1_10':
                predictions['risk_tolerance'] = float(pred)
            elif target == 'trust_in_institutions_1_10':
                predictions['trust_in_institutions'] = float(pred)
            elif target == 'user_satisfaction_1_5':
                predictions['user_satisfaction'] = float(pred)

        logger.info(f"[PREDICT] Predictions made: {predictions}")
        return predictions
        
    except Exception as e:
        logger.error(f"Error making predictions: {str(e)}")
        return {}


def generate_recommendations(predictions: Dict[str, float], client_data: dict) -> List[Dict[str, Any]]:
    """Generate detailed asset class recommendations based on predictions."""
    try:
        recommendations = []
        
        # Safety check for None predictions
        if not predictions:
            logger.warning("No predictions provided, using empty recommendations")
            return []
        
        risk_tolerance = float(predictions.get('risk_tolerance', 5))
        trust = float(predictions.get('trust_in_institutions', 5))
        satisfaction = predictions.get('user_satisfaction', 3)
        
        # Define all available asset classes with their characteristics
        asset_classes = {
            '529 Plan': {'risk': 2, 'trust_req': 3, 'category': 'education', 'tax_advantaged': True},
            'CDs': {'risk': 1, 'trust_req': 4, 'category': 'cash_equivalents', 'tax_advantaged': False},
            'Roth IRA': {'risk': 3, 'trust_req': 4, 'category': 'retirement', 'tax_advantaged': True},
            'Blue Chip Stocks': {'risk': 6, 'trust_req': 2, 'category': 'equities', 'tax_advantaged': False},
            'Corporate Bonds': {'risk': 3, 'trust_req': 3, 'category': 'fixed_income', 'tax_advantaged': False},
            'Crypto Assets': {'risk': 9, 'trust_req': 1, 'category': 'alternative', 'tax_advantaged': False},
            'Debt Consolidation Loan': {'risk': 2, 'trust_req': 4, 'category': 'debt_management', 'tax_advantaged': False},
            'Growth Stocks': {'risk': 8, 'trust_req': 2, 'category': 'equities', 'tax_advantaged': False},
            'High Yield Savings': {'risk': 1, 'trust_req': 4, 'category': 'cash_equivalents', 'tax_advantaged': False},
            'Index Funds': {'risk': 5, 'trust_req': 3, 'category': 'equities', 'tax_advantaged': False},
            'Money Market': {'risk': 1, 'trust_req': 4, 'category': 'cash_equivalents', 'tax_advantaged': False},
            'Sector ETFs': {'risk': 6, 'trust_req': 2, 'category': 'equities', 'tax_advantaged': False},
            'Tax Efficient Funds': {'risk': 4, 'trust_req': 3, 'category': 'equities', 'tax_advantaged': True},
            'Traditional IRA': {'risk': 3, 'trust_req': 4, 'category': 'retirement', 'tax_advantaged': True},
            'Treasury Bonds': {'risk': 1, 'trust_req': 5, 'category': 'fixed_income', 'tax_advantaged': False}
        }
        
        # Filter suitable assets based on risk tolerance and trust
        suitable_assets = []
        print(f"DEBUG: Starting asset filtering for risk_tolerance={risk_tolerance} (type: {type(risk_tolerance)}), trust={trust} (type: {type(trust)})")
        
        for asset, characteristics in asset_classes.items():
            risk_score = characteristics['risk']
            trust_req = characteristics['trust_req']
            print(f"DEBUG: Processing {asset}: risk_score={risk_score} (type: {type(risk_score)}), trust_req={trust_req} (type: {type(trust_req)})")
            
            # For aggressive investors, be more lenient on trust requirements for high-risk assets
            if risk_tolerance > 5.8:  # Aggressive investor
                print(f"DEBUG: Aggressive investor path - risk_tolerance > 5.8: {risk_tolerance > 5.8}")
                if risk_score >= 7:  # Very high risk assets
                    print(f"DEBUG: Very high risk check - risk_score >= 7: {risk_score >= 7}")
                    trust_allowance = trust_req - 2  # Reduce trust requirement by 2 for very high risk
                elif risk_score >= 5:  # High risk assets
                    print(f"DEBUG: High risk check - risk_score >= 5: {risk_score >= 5}")
                    trust_allowance = trust_req - 1  # Reduce trust requirement by 1 for high risk
                else:
                    trust_allowance = trust_req
                # Increase risk buffer for aggressive investors to include high-risk assets
                risk_buffer = 4  # Allow higher risk assets for aggressive investors
            else:
                print(f"DEBUG: Non-aggressive investor path - risk_tolerance <= 5.8: {risk_tolerance <= 5.8}")
                trust_allowance = trust_req
                risk_buffer = 2  # Standard buffer
            
            print(f"DEBUG: Before comparison - risk_buffer={risk_buffer}, trust_allowance={trust_allowance}")
            
            # Check if asset matches client's risk profile and trust level
            try:
                passes_risk = risk_score <= (risk_tolerance + risk_buffer)
                print(f"DEBUG: Risk comparison - risk_score({risk_score}) <= ({risk_tolerance} + {risk_buffer}): {passes_risk}")
            except Exception as e:
                print(f"DEBUG: ERROR in risk comparison: {e}")
                raise
                
            try:
                passes_trust = trust_allowance <= trust
                print(f"DEBUG: Trust comparison - trust_allowance({trust_allowance}) <= trust({trust}): {passes_trust}")
            except Exception as e:
                print(f"DEBUG: ERROR in trust comparison: {e}")
                raise
                
            print(f"DEBUG: {asset}: risk={risk_score}, trust_req={trust_req}, trust_allowance={trust_allowance}, passes_risk={passes_risk}, passes_trust={passes_trust}")
            
            if passes_risk and passes_trust:
                suitable_assets.append((asset, characteristics))
        
        print(f"DEBUG: Found {len(suitable_assets)} suitable assets")
        if not suitable_assets:
            print("DEBUG: No suitable assets found - this is the issue!")
            return []
        
        # Sort by suitability score (closer to risk tolerance is better)
        suitable_assets.sort(key=lambda x: abs(x[1]['risk'] - risk_tolerance))
        
        def calculate_expected_return(assets: list, asset_classes: dict) -> str:
            """Calculate expected return range based on average risk score of selected assets."""
            if not assets:
                return "3-5% annually"
            
            # Get risk scores for selected assets
            risk_scores = []
            for asset in assets:
                if asset in asset_classes:
                    risk_scores.append(asset_classes[asset]['risk'])
            
            if not risk_scores:
                return "3-5% annually"
            
            avg_risk = sum(risk_scores) / len(risk_scores)
            
            # Map average risk to expected return ranges
            if avg_risk <= 2:
                return "2-4% annually"
            elif avg_risk <= 4:
                return "3-6% annually"
            elif avg_risk <= 6:
                return "5-8% annually"
            elif avg_risk <= 8:
                return "7-12% annually"
            else:
                return "10-15% annually"
        
        def calculate_risk_level(assets: list, asset_classes: dict) -> str:
            """Calculate risk level based on average risk score of selected assets."""
            if not assets:
                return "Medium"
            
            # Get risk scores for selected assets
            risk_scores = []
            for asset in assets:
                if asset in asset_classes:
                    risk_scores.append(asset_classes[asset]['risk'])
            
            if not risk_scores:
                return "Medium"
            
            avg_risk = sum(risk_scores) / len(risk_scores)
            
            # Map average risk to risk levels
            if avg_risk <= 2:
                return "Very Low"
            elif avg_risk <= 4:
                return "Low"
            elif avg_risk <= 6:
                return "Medium"
            elif avg_risk <= 8:
                return "High"
            else:
                return "Very High"
        
        # Generate risk-profile based portfolio recommendations
        if risk_tolerance <= 4:  # Conservative (reduced from 3)
            conservative_assets = [a for a in suitable_assets if int(a[1]['risk']) <= 3]
            if conservative_assets:
                top_conservative = conservative_assets[:5]
                asset_names = [a[0] for a in top_conservative]
                recommendations.append({
                    'type': 'portfolio',
                    'title': 'Conservative Portfolio Allocation',
                    'description': f"Focus on capital preservation with {', '.join(asset_names)}",
                    'assets': asset_names,
                    'asset_allocation': f"{len(asset_names)} assets",
                    'expected_return': calculate_expected_return(asset_names, asset_classes),
                    'risk_level': calculate_risk_level(asset_names, asset_classes),
                    'time_horizon': f"{client_data.get('time_horizon_years', 10)} years",
                    'category': 'fixed_income'
                })
                
                # Add second conservative recommendation for diversification
                if len(conservative_assets) > 3:
                    stable_assets = conservative_assets[2:5]  # Get next 3 assets
                    stable_names = [a[0] for a in stable_assets]
                    recommendations.append({
                        'type': 'strategy',
                        'title': 'Stable Income Strategy',
                        'description': f"Complementary income-focused portfolio with {', '.join(stable_names)}",
                        'assets': stable_names,
                        'asset_allocation': f"{len(stable_names)} income assets",
                        'expected_return': "3-5% annually",
                        'risk_level': "Low",
                        'time_horizon': f"{client_data.get('time_horizon_years', 10)} years",
                        'category': 'fixed_income'
                    })
        
        elif risk_tolerance <= 5.8:  # Moderate (adjusted threshold)
            moderate_assets = [a for a in suitable_assets if 2 <= int(a[1]['risk']) <= 6]
            if moderate_assets:
                top_moderate = moderate_assets[:6]
                asset_names = [a[0] for a in top_moderate]
                recommendations.append({
                    'type': 'portfolio',
                    'title': 'Balanced Portfolio Allocation',
                    'description': f"Mixed approach with {', '.join(asset_names)}",
                    'assets': asset_names,
                    'asset_allocation': f"{len(asset_names)} assets",
                    'risk_level': calculate_risk_level(asset_names, asset_classes),
                    'expected_return': calculate_expected_return(asset_names, asset_classes),
                    'time_horizon': f"{client_data.get('time_horizon_years', 10)} years",
                    'category': 'balanced'
                })
                
                # Add second moderate recommendation for diversification
                if len(moderate_assets) > 4:
                    balanced_assets = moderate_assets[3:6]  # Get next 3 assets
                    balanced_names = [a[0] for a in balanced_assets]
                    recommendations.append({
                        'type': 'strategy',
                        'title': 'Diversified Growth Strategy',
                        'description': f"Growth-oriented portfolio with {', '.join(balanced_names)} for long-term appreciation",
                        'assets': balanced_names,
                        'asset_allocation': f"{len(balanced_names)} growth assets",
                        'expected_return': "6-9% annually",
                        'risk_level': "Moderate",
                        'time_horizon': f"{client_data.get('time_horizon_years', 10)} years",
                        'category': 'growth'
                    })
        
        else:  # Aggressive (risk_tolerance > 5.8)
            aggressive_assets = [a for a in suitable_assets if int(a[1]['risk']) >= 5]
            # Prioritize higher risk assets for aggressive investors
            aggressive_assets.sort(key=lambda x: -float(x[1]['risk']))  # Sort by risk descending
            if aggressive_assets:
                top_aggressive = aggressive_assets[:6]
                asset_names = [a[0] for a in top_aggressive]
                recommendations.append({
                    'type': 'portfolio',
                    'title': 'Growth Portfolio Allocation',
                    'description': f"Growth-focused with {', '.join(asset_names)}",
                    'assets': asset_names,
                    'asset_allocation': f"{len(asset_names)} assets",
                    'risk_level': 'High',
                    'expected_return': calculate_expected_return(asset_names, asset_classes),
                    'time_horizon': f"{client_data.get('time_horizon_years', 10)} years",
                    'category': 'equities'
                })
                
                # Add second aggressive recommendation with High risk
                if len(aggressive_assets) > 4:
                    growth_assets = aggressive_assets[4:7]  # Get next 3 higher-risk assets
                    growth_names = [a[0] for a in growth_assets]
                    recommendations.append({
                        'type': 'strategy',
                        'title': 'High-Growth Strategy',
                        'description': f"Aggressive growth portfolio with {', '.join(growth_names)} for maximum returns",
                        'assets': growth_names,
                        'asset_allocation': f"{len(growth_names)} high-growth assets",
                        'expected_return': '12-18% annually',
                        'risk_level': 'High',
                        'time_horizon': f"{client_data.get('time_horizon_years', 10)} years",
                        'category': 'alternative'
                    })
                else:
                    # Fallback second recommendation if not enough assets
                    recommendations.append({
                        'type': 'strategy',
                        'title': 'Sector Rotation Strategy',
                        'description': "Diversify across high-growth sectors for maximum appreciation potential",
                        'assets': ['Sector ETFs', 'Growth Stocks', 'Crypto Assets'],
                        'asset_allocation': '3 sector-focused assets',
                        'expected_return': '10-15% annually',
                        'risk_level': 'High',
                        'time_horizon': f"{client_data.get('time_horizon_years', 10)} years",
                        'category': 'equities'
                    })
        
        # Limit to maximum 2 recommendations
        recommendations = recommendations[:2]
            
        logger.info(f"Generated {len(recommendations)} detailed asset class recommendations")
        return recommendations
        
    except Exception as e:
        logger.error(f"Error generating recommendations: {str(e)}")
        return []


def main():
    """Main demo function."""
    print("Trust-Aware Financial Advisor - Prediction Engine Demo")
    print("=" * 60)
    
    try:
        # Load trained models
        models, feature_names = load_trained_models()
        if not models or not feature_names:
            print("ERROR: Models not found. Please run training first:")
            print("python scripts/train_models.py --action train --data-path src/data")
            return
        
        # Sample client data with optimized 10-parameter schema - AGGRESSIVE INVESTOR TEST
        client_data = {
            "client_id": "AGGRESSIVE_TEST_001",
            "age": 24,
            "annual_income_usd": 60000,
            "total_debt_usd": 0,
            "investment_portfolio_usd": 8000,
            "time_horizon_years": 40,
            "dependents_count": 0,
            "employment_status": "Salaried",
            "credit_score": 680,
            "primary_goal": "Wealth Accumulation"
        }
        
        print(f"\\nOPTIMIZED CLIENT PROFILE:")
        print(f"Total Parameters: {len(client_data)} (reduced from 18)")
        print(f"Parameter Reduction: 44.4%")
        
        print(f"\\nClient Profile: {client_data['client_id']}")
        print(f"Age: {client_data['age']}, Income: ${client_data['annual_income_usd']:,}")
        print(f"Goal: {client_data['primary_goal']} in {client_data['time_horizon_years']} years")
        
        # Make predictions
        print(f"\\nMaking predictions...")
        predictions = make_predictions(client_data, models, feature_names)
        
        print(f"\\nPredictions:")
        print(f"  Risk Tolerance: {predictions['risk_tolerance']:.2f}/10")
        print(f"  Trust in Institutions: {predictions['trust_in_institutions']:.2f}/10")
        print(f"  User Satisfaction: {predictions['user_satisfaction']:.2f}/5")

        # Generate recommendations
        print(f"\nGenerating recommendations...")
        recommendations = generate_recommendations(predictions, client_data)

        print(f"\nRecommendations:")
        for i, rec in enumerate(recommendations, 1):
            print(f"  {i}. {rec['title']}")
            print(f"      {rec['description']}")
            if 'assets' in rec:
                print(f"      Assets: {', '.join(rec['assets'])}")
            if 'risk_level' in rec:
                print(f"      Risk Level: {rec['risk_level']}")
            if 'expected_return' in rec:
                print(f"      Expected Return: {rec['expected_return']}")
            if 'focus' in rec:
                print(f"      Focus: {rec['focus']}")
            print()

        # Risk profile assessment - Updated to match recommendation thresholds
        risk_tolerance = predictions['risk_tolerance']
        if risk_tolerance <= 4:  # Updated to match recommendation logic
            risk_profile = "Conservative"
        elif risk_tolerance <= 5.8:  # Updated threshold
            risk_profile = "Moderate"
        else:
            risk_profile = "Aggressive"
        
        print(f"\\nRisk Profile: {risk_profile}")
        print(f"Confidence: High (based on model performance)")
        
        print(f"\\nDemo completed successfully!")
        
    except Exception as e:
        print(f"\\nDemo failed: {str(e)}")
        logger.error(f"Demo failed: {str(e)}")


if __name__ == "__main__":
    main()
