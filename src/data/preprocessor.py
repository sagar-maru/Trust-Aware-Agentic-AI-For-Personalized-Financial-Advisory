"""
Data preprocessing utilities for the Trust-Aware Financial Advisor system.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import warnings

from ..utils.exceptions import DataValidationError
from ..utils.logging import app_logger


class FinancialDataPreprocessor:
    """Preprocessor for financial advisory data."""
    
    def __init__(self):
        self.numeric_features = [
            'age', 'annual_income_usd', 'dependents_count', 'credit_score',
            'total_debt_usd', 'monthly_expenses_usd', 'emergency_fund_months',
            'investment_portfolio_usd', 'time_horizon_years', 'target_amount_usd',
            'session_duration_min', 'debt_income_ratio', 'savings_rate',
            'portfolio_income_ratio', 'log_income', 'log_portfolio',
            'age_squared', 'income_x_debt', 'portfolio_x_age'
        ]
        
        self.categorical_features = [
            'employment_status', 'marital_status', 'preferred_channel',
            'checkin_frequency', 'primary_goal'
        ]
        
        self.target_features = [
            'risk_tolerance_1_10', 'trust_in_institutions_1_10', 'user_satisfaction_1_5'
        ]
        
        self.text_features = [
            'topics_discussed', 'recommended_products'
        ]
        
        self.preprocessor = None
        self.feature_encoders = {}
        self.scalers = {}
        self.is_fitted = False
    
    def validate_data(self, df: pd.DataFrame) -> None:
        """Validate the input data."""
        required_columns = set(self.numeric_features + self.categorical_features + self.target_features)
        missing_columns = required_columns - set(df.columns)
        
        if missing_columns:
            raise DataValidationError(f"Missing required columns: {missing_columns}")
        
        # Check for reasonable value ranges
        if 'age' in df.columns:
            if df['age'].min() < 18 or df['age'].max() > 120:
                raise DataValidationError("Age values out of reasonable range (18-120)")
        
        if 'annual_income_usd' in df.columns:
            if df['annual_income_usd'].min() < 0:
                raise DataValidationError("Annual income cannot be negative")
        
        app_logger.info("Data validation passed")
    
    def create_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create engineered features."""
        df = df.copy()
        
        # Create log features if they don't exist
        if 'log_income' not in df.columns and 'annual_income_usd' in df.columns:
            df['log_income'] = np.log1p(df['annual_income_usd'])
        
        if 'log_portfolio' not in df.columns and 'investment_portfolio_usd' in df.columns:
            df['log_portfolio'] = np.log1p(df['investment_portfolio_usd'])
        
        # Create interaction features
        if 'age_squared' not in df.columns and 'age' in df.columns:
            df['age_squared'] = df['age'] ** 2
        
        if 'income_x_debt' not in df.columns and all(col in df.columns for col in ['annual_income_usd', 'total_debt_usd']):
            df['income_x_debt'] = df['annual_income_usd'] * df['total_debt_usd']
        
        if 'portfolio_x_age' not in df.columns and all(col in df.columns for col in ['investment_portfolio_usd', 'age']):
            df['portfolio_x_age'] = df['investment_portfolio_usd'] * df['age']
        
        # Create derived ratios
        if all(col in df.columns for col in ['total_debt_usd', 'annual_income_usd']):
            df['debt_income_ratio'] = df['total_debt_usd'] / (df['annual_income_usd'] + 1e-6)
        
        if all(col in df.columns for col in ['monthly_expenses_usd', 'annual_income_usd']):
            df['savings_rate'] = (df['annual_income_usd'] - 12 * df['monthly_expenses_usd']) / (df['annual_income_usd'] + 1e-6)
        
        if all(col in df.columns for col in ['investment_portfolio_usd', 'annual_income_usd']):
            df['portfolio_income_ratio'] = df['investment_portfolio_usd'] / (df['annual_income_usd'] + 1e-6)
        
        # Create income groups
        if 'annual_income_usd' in df.columns:
            df['income_group'] = pd.cut(
                df['annual_income_usd'],
                bins=[0, 50000, 100000, 200000, np.inf],
                labels=['Low', 'Middle', 'Upper Middle', 'High']
            )
        
        # Create risk profile groups
        if 'risk_tolerance_1_10' in df.columns:
            df['risk_profile'] = pd.cut(
                df['risk_tolerance_1_10'],
                bins=[0, 3, 7, 10],
                labels=['Conservative', 'Balanced', 'Aggressive']
            )
        
        app_logger.info("Feature engineering completed")
        return df
    
    def build_preprocessor(self) -> ColumnTransformer:
        """Build the preprocessing pipeline."""
        numeric_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ])
        
        categorical_transformer = Pipeline(steps=[
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        preprocessor = ColumnTransformer(
            transformers=[
                ('num', numeric_transformer, self.numeric_features),
                ('cat', categorical_transformer, self.categorical_features)
            ],
            remainder='drop'
        )
        
        return preprocessor
    
    def fit(self, df: pd.DataFrame) -> 'FinancialDataPreprocessor':
        """Fit the preprocessor to the data."""
        self.validate_data(df)
        
        # Create engineered features
        df = self.create_features(df)
        
        # Update feature lists with new engineered features
        self._update_feature_lists(df)
        
        # Build and fit preprocessor
        self.preprocessor = self.build_preprocessor()
        
        # Separate features and targets
        feature_columns = [col for col in df.columns if col not in self.target_features + ['client_id']]
        X = df[feature_columns]
        
        # Fit preprocessor
        self.preprocessor.fit(X)
        
        # Store feature names after preprocessing
        self._store_feature_names()
        
        self.is_fitted = True
        app_logger.info("Preprocessor fitted successfully")
        
        return self
    
    def transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Transform the data using fitted preprocessor."""
        if not self.is_fitted:
            raise DataValidationError("Preprocessor must be fitted before transforming data")
        
        # Create engineered features
        df = self.create_features(df)
        
        # Separate features and targets
        feature_columns = [col for col in df.columns if col not in self.target_features + ['client_id']]
        X = df[feature_columns]
        
        # Transform features
        X_transformed = self.preprocessor.transform(X)
        
        # Extract targets if available
        y = None
        available_targets = [col for col in self.target_features if col in df.columns]
        if available_targets:
            y = df[available_targets].values
        
        app_logger.info(f"Data transformed: {X_transformed.shape}")
        
        return X_transformed, y
    
    def fit_transform(self, df: pd.DataFrame) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Fit the preprocessor and transform the data."""
        return self.fit(df).transform(df)
    
    def _update_feature_lists(self, df: pd.DataFrame) -> None:
        """Update feature lists based on available columns."""
        available_numeric = [col for col in self.numeric_features if col in df.columns]
        available_categorical = [col for col in self.categorical_features if col in df.columns]
        
        # Add engineered features
        engineered_features = [
            'log_income', 'log_portfolio', 'age_squared', 'income_x_debt',
            'portfolio_x_age', 'debt_income_ratio', 'savings_rate',
            'portfolio_income_ratio'
        ]
        
        available_engineered = [col for col in engineered_features if col in df.columns]
        
        self.numeric_features = available_numeric + available_engineered
        
        # Add new categorical features
        if 'income_group' in df.columns:
            self.categorical_features.append('income_group')
        if 'risk_profile' in df.columns:
            self.categorical_features.append('risk_profile')
    
    def _store_feature_names(self) -> None:
        """Store feature names after preprocessing."""
        if self.preprocessor is None:
            return
        
        # Get feature names after one-hot encoding
        feature_names = []
        
        # Numeric features keep their names
        numeric_features = [col for col in self.numeric_features if col in self.preprocessor.named_transformers_['num'].get_feature_names_out()]
        feature_names.extend(numeric_features)
        
        # Categorical features are one-hot encoded
        if hasattr(self.preprocessor.named_transformers_['cat']['onehot'], 'get_feature_names_out'):
            cat_features = self.preprocessor.named_transformers_['cat']['onehot'].get_feature_names_out(self.categorical_features)
            feature_names.extend(cat_features)
        
        self.feature_names = feature_names
    
    def get_feature_names(self) -> List[str]:
        """Get feature names after preprocessing."""
        if not self.is_fitted:
            raise DataValidationError("Preprocessor must be fitted first")
        return getattr(self, 'feature_names', [])
    
    def inverse_transform_predictions(self, predictions: np.ndarray, target_name: str) -> np.ndarray:
        """Inverse transform predictions to original scale."""
        # For now, return predictions as-is
        # This can be extended if we apply transformations to targets
        return predictions
