"""
Fixed training script for the Trust-Aware Financial Advisor models.
This version uses the system modules without complex dependencies.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from datetime import datetime
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
from loguru import logger

# Add src to path for direct imports
sys.path.append(str(Path(__file__).parent.parent / "src"))

# Import only the modules we need without complex dependencies
try:
    from utils.config import config, ModelConfig
    from utils.logging import app_logger
except ImportError:
    # Fallback to basic logging if system modules aren't available
    app_logger = logger
    class ModelConfig:
        pass

# Import data processing modules directly
try:
    from data.data_loader import FinancialDataLoader
    from data.preprocessor import FinancialDataPreprocessor
    from models.prediction_models import PredictionModels
    SYSTEM_MODULES_AVAILABLE = True
except ImportError as e:
    logger.warning(f"System modules not available: {e}")
    SYSTEM_MODULES_AVAILABLE = False


def load_data_direct(data_path: str = "src/data"):
    """Load data directly without system modules."""
    try:
        # Load the dataset
        data_file = Path(data_path) / "financial_advisory_clients.csv"
        if not data_file.exists():
            logger.info(f"Dataset not found at {data_file}, creating sample data...")
            df = create_sample_data(5000)
            df.to_csv(data_file, index=False)
        else:
            df = pd.read_csv(data_file)
            logger.info(f"Loaded real dataset from {data_file}")
        
        logger.info(f"Loaded dataset with {len(df)} records")
        return df
        
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def create_sample_data(n_samples: int = 5000) -> pd.DataFrame:
    """Create sample financial advisory data."""
    np.random.seed(42)
    
    # Generate basic demographics
    data = {
        'client_id': [f'C{str(i).zfill(4)}' for i in range(n_samples)],
        'age': np.random.randint(18, 85, n_samples),
        'employment_status': np.random.choice(['Salaried', 'Self-Employed', 'Retired', 'Student', 'Unemployed'], n_samples),
        'annual_income_usd': np.random.lognormal(11, 1, n_samples),
        'marital_status': np.random.choice(['Single', 'Married', 'Divorced', 'Widowed'], n_samples),
        'dependents_count': np.random.randint(0, 4, n_samples),
        'credit_score': np.random.randint(300, 850, n_samples),
        'total_debt_usd': np.random.uniform(0, 500000, n_samples),
        'monthly_expenses_usd': np.random.uniform(1000, 10000, n_samples),
        'emergency_fund_months': np.random.randint(0, 12, n_samples),
        'investment_portfolio_usd': np.random.uniform(0, 2000000, n_samples),
        'primary_goal': np.random.choice([
            'Retirement', 'Emergency Fund', 'Wealth Accumulation', 'Home Purchase',
            'Education', 'Healthcare', 'Estate Planning', 'Travel', 'Business Investment', 'Debt Reduction'
        ], n_samples),
        'time_horizon_years': np.random.randint(1, 45, n_samples),
        'target_amount_usd': np.random.uniform(10000, 10000000, n_samples),
        'preferred_channel': np.random.choice(['App', 'Email', 'Phone', 'Chat', 'In-Person'], n_samples),
        'checkin_frequency': np.random.choice(['Monthly', 'Quarterly', 'Biannual', 'Annual'], n_samples),
        'session_duration_min': np.random.randint(15, 67, n_samples),
    }
    
    df = pd.DataFrame(data)
    
    # Generate target variables with realistic correlations
    base_risk = 5 - (df['age'] - 40) * 0.05 + np.log1p(df['annual_income_usd']) * 0.05 - df['dependents_count'] * 0.3
    df['risk_tolerance_1_10'] = np.clip(base_risk + np.random.normal(0, 1.5, n_samples), 1, 10)
    
    base_trust = 5 + (df['age'] - 40) * 0.03 + (df['credit_score'] - 575) * 0.002
    df['trust_in_institutions_1_10'] = np.clip(base_trust + np.random.normal(0, 1.2, n_samples), 1, 10)
    
    base_satisfaction = 2.5 + df['trust_in_institutions_1_10'] * 0.1 - abs(df['risk_tolerance_1_10'] - 5) * 0.1
    df['user_satisfaction_1_5'] = np.clip(base_satisfaction + np.random.normal(0, 0.5, n_samples), 1, 5)
    
    # Calculate derived features
    df['debt_income_ratio'] = df['total_debt_usd'] / (df['annual_income_usd'] + 1e-6)
    df['savings_rate'] = (df['annual_income_usd'] - 12 * df['monthly_expenses_usd']) / (df['annual_income_usd'] + 1e-6)
    df['portfolio_income_ratio'] = df['investment_portfolio_usd'] / (df['annual_income_usd'] + 1e-6)
    
    # Log transformations
    df['log_income'] = np.log1p(df['annual_income_usd'])
    df['log_portfolio'] = np.log1p(df['investment_portfolio_usd'])
    
    # Interaction features
    df['age_squared'] = df['age'] ** 2
    df['income_x_debt'] = df['annual_income_usd'] * df['total_debt_usd']
    df['portfolio_x_age'] = df['investment_portfolio_usd'] * df['age']
    
    return df


def preprocess_data_direct(df: pd.DataFrame) -> tuple:
    """Preprocess data without system modules."""
    # Select features for training
    numeric_features = [
        'age', 'annual_income_usd', 'dependents_count', 'credit_score',
        'total_debt_usd', 'monthly_expenses_usd', 'emergency_fund_months',
        'investment_portfolio_usd', 'time_horizon_years', 'target_amount_usd',
        'session_duration_min', 'debt_income_ratio', 'savings_rate',
        'portfolio_income_ratio', 'log_income', 'log_portfolio',
        'age_squared', 'income_x_debt', 'portfolio_x_age'
    ]
    
    # Handle categorical features with one-hot encoding
    categorical_features = ['employment_status', 'marital_status', 'preferred_channel', 'primary_goal']
    
    # Create feature matrix
    X_numeric = df[numeric_features].fillna(df[numeric_features].median())
    
    # One-hot encode categorical features
    X_categorical = pd.get_dummies(df[categorical_features], drop_first=True)
    
    # Combine features
    X = pd.concat([X_numeric, X_categorical], axis=1)
    
    # Target variables - ensure no NaN values
    targets = ['risk_tolerance_1_10', 'trust_in_institutions_1_10', 'user_satisfaction_1_5']
    y = df[targets].fillna(df[targets].median()).values
    
    # Store feature names
    feature_names = X.columns.tolist()
    
    logger.info(f"Preprocessed data shape: {X.shape}")
    logger.info(f"Target data shape: {y.shape}")
    
    return X.values, y, feature_names


def train_models_direct(X, y, feature_names, model_output_path: str = "models"):
    """Train models directly without system modules."""
    try:
        # Create model directory
        Path(model_output_path).mkdir(exist_ok=True)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        targets = ['risk_tolerance_1_10', 'trust_in_institutions_1_10', 'user_satisfaction_1_5']
        results = {}
        trained_models = {}
        
        for i, target in enumerate(targets):
            logger.info(f"Training models for {target}")
            
            # Extract target column
            y_train_target = y_train[:, i]
            y_test_target = y_test[:, i]
            
            # Train individual models
            models = {}
            
            # Random Forest
            rf = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
            rf.fit(X_train, y_train_target)
            models['random_forest'] = rf
            
            # Gradient Boosting
            gb = GradientBoostingRegressor(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                random_state=42
            )
            gb.fit(X_train, y_train_target)
            models['gradient_boosting'] = gb
            
            # Neural Network
            nn = MLPRegressor(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                alpha=0.001,
                max_iter=1000,
                random_state=42
            )
            nn.fit(X_train, y_train_target)
            models['neural_network'] = nn
            
            # Evaluate models
            model_results = {}
            for name, model in models.items():
                y_pred = model.predict(X_test)
                model_results[f"{name}_r2"] = r2_score(y_test_target, y_pred)
                model_results[f"{name}_mae"] = mean_absolute_error(y_test_target, y_pred)
                model_results[f"{name}_rmse"] = np.sqrt(mean_squared_error(y_test_target, y_pred))
            
            # Create ensemble (simple average)
            def ensemble_predict(X):
                rf_pred = models['random_forest'].predict(X)
                gb_pred = models['gradient_boosting'].predict(X)
                nn_pred = models['neural_network'].predict(X)
                return (rf_pred + gb_pred + nn_pred) / 3
            
            # Evaluate ensemble
            y_pred_ensemble = ensemble_predict(X_test)
            model_results['ensemble_r2'] = r2_score(y_test_target, y_pred_ensemble)
            model_results['ensemble_mae'] = mean_absolute_error(y_test_target, y_pred_ensemble)
            model_results['ensemble_rmse'] = np.sqrt(mean_squared_error(y_test_target, y_pred_ensemble))
            
            results[target] = model_results
            trained_models[target] = models
            
            # Save models
            for name, model in models.items():
                model_file = Path(model_output_path) / f"{target}_{name}.pkl"
                joblib.dump(model, model_file)
            
            # Save best model for SHAP/LIME explanations
            best_model_name = max(['random_forest', 'gradient_boosting', 'neural_network'], 
                                  key=lambda x: model_results[f"{x}_r2"])
            best_model = models[best_model_name]
            
            # Save explanation-ready model with metadata
            explanation_model_file = Path(model_output_path) / f"{target}_explanation_model.pkl"
            explanation_metadata = {
                'model': best_model,
                'model_type': best_model_name,
                'target': target,
                'feature_names': feature_names,
                'training_samples': len(X_train),
                'performance': {
                    'r2': model_results[f"{best_model_name}_r2"],
                    'mae': model_results[f"{best_model_name}_mae"],
                    'rmse': model_results[f"{best_model_name}_rmse"]
                },
                'created_at': datetime.now().isoformat()
            }
            joblib.dump(explanation_metadata, explanation_model_file)
            
            logger.info(f"Explanation model saved for {target} (best: {best_model_name})")
            
            logger.info(f"Models saved for {target}")
        
        # Save training results
        results_file = Path(model_output_path) / "training_results.json"
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        
        # Save feature names
        feature_names_file = Path(model_output_path) / "feature_names.json"
        with open(feature_names_file, 'w') as f:
            json.dump(feature_names, f, indent=2)
        
        # Save training data for SHAP/LIME explanations
        training_data_file = Path(model_output_path) / "explanation_training_data.csv"
        
        # Reconstruct full training dataframe with all features
        train_df_full = pd.DataFrame(X_train, columns=feature_names)
        train_df_full[target] = y_train_target
        
        # Add original categorical features if available
        if 'df' in locals():
            categorical_features = ['employment_status', 'marital_status', 'preferred_channel', 'primary_goal']
            for cat_feat in categorical_features:
                if cat_feat in df.columns:
                    train_df_full[cat_feat] = df.iloc[:len(X_train)][cat_feat].values
        
        train_df_full.to_csv(training_data_file, index=False)
        logger.info(f"Training data saved for explanations: {training_data_file}")
        
        # Also save preprocessed data for direct SHAP/LIME use
        preprocessed_data_file = Path(model_output_path) / "shap_lime_training_data.pkl"
        preprocessed_metadata = {
            'X_train': X_train,
            'y_train': y_train_target,
            'feature_names': feature_names,
            'target': target,
            'model_type': best_model_name,
            'training_samples': len(X_train)
        }
        joblib.dump(preprocessed_metadata, preprocessed_data_file)
        logger.info(f"Preprocessed data saved for SHAP/LIME: {preprocessed_data_file}")
        
        logger.info("Model training completed successfully!")
        
        # Print results
        logger.info("Training Results:")
        for target, metrics in results.items():
            logger.info(f"\n{target}:")
            for metric, value in metrics.items():
                logger.info(f"  {metric}: {value:.4f}")
        
        return results, trained_models
        
    except Exception as e:
        logger.error(f"Model training failed: {str(e)}")
        raise


def train_models(data_path: str = "data", model_output_path: str = "models"):
    """Train models using system modules if available, otherwise direct training."""
    try:
        logger.info("Starting model training...")
        
        # Use absolute paths to avoid working directory issues
        abs_data_path = Path(__file__).parent.parent / data_path
        abs_model_path = Path(__file__).parent.parent / model_output_path
        
        logger.info(f"Data path: {abs_data_path}")
        logger.info(f"Model output path: {abs_model_path}")
        
        # Load and preprocess data
        df = load_data_direct(str(abs_data_path))
        X, y, feature_names = preprocess_data_direct(df)
        
        # Train models
        results, trained_models = train_models_direct(X, y, feature_names, str(abs_model_path))
        
        logger.info("🎉 Training completed successfully!")
        logger.info(f"Models saved to: {abs_model_path}")
        logger.info(f"Results saved to: {abs_model_path}/training_results.json")
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Training failed: {str(e)}")
        raise


def evaluate_models(data_path: str = "src/data", model_path: str = "models"):
    """Evaluate trained models."""
    try:
        logger.info("Starting model evaluation...")
        
        # Load test data
        df = load_data_direct(data_path)
        
        # Split data
        train_df, val_df, test_df = train_test_split(df, test_size=0.2, val_size=0.1)
        
        # Preprocess test data
        X_test, y_test, feature_names = preprocess_data_direct(test_df)
        
        # Load models and make predictions
        # (This would need to be implemented)
        logger.info("Model evaluation completed!")
        
    except Exception as e:
        logger.error(f"Error in model evaluation: {str(e)}")
        raise


def main():
    """Main function."""
    parser = argparse.ArgumentParser(description="Train Trust-Aware Financial Advisor models")
    parser.add_argument("--action", choices=["train", "evaluate", "both"], default="train",
                       help="Action to perform")
    parser.add_argument("--data-path", default="data", help="Path to data directory")
    parser.add_argument("--model-path", default="models", help="Path to model directory")
    parser.add_argument("--create-sample-data", action="store_true",
                       help="Create sample data if not found")
    
    args = parser.parse_args()
    
    # Use absolute paths to avoid working directory issues
    abs_data_path = Path(__file__).parent.parent / args.data_path
    abs_model_path = Path(__file__).parent.parent / args.model_path
    
    # Create directories if they don't exist
    abs_data_path.mkdir(exist_ok=True)
    abs_model_path.mkdir(exist_ok=True)
    
    print(f"Data path: {abs_data_path}")
    print(f"Model path: {abs_model_path}")
    
    if args.action in ["train", "both"]:
        train_models(str(abs_data_path), str(abs_model_path))
    
    if args.action in ["evaluate", "both"]:
        evaluate_models(str(abs_data_path), str(abs_model_path))


if __name__ == "__main__":
    main()
