"""
Data loading utilities for the Trust-Aware Financial Advisor system.
"""

import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any, Union
from pathlib import Path
import json
import pickle
from datetime import datetime, timedelta

from ..utils.exceptions import DataValidationError
from ..utils.logging import app_logger


class FinancialDataLoader:
    """Data loader for financial advisory datasets."""
    
    def __init__(self, data_path: str = "data"):
        self.data_path = Path(data_path)
        self.data_path.mkdir(exist_ok=True)
        self._cached_data = {}
    
    def load_csv(self, filename: str, **kwargs) -> pd.DataFrame:
        """Load data from CSV file."""
        file_path = self.data_path / filename
        
        if not file_path.exists():
            raise DataValidationError(f"Data file not found: {file_path}")
        
        try:
            df = pd.read_csv(file_path, **kwargs)
            app_logger.info(f"Loaded {len(df)} records from {filename}")
            return df
        except Exception as e:
            raise DataValidationError(f"Error loading CSV file {filename}: {str(e)}")
    
    def load_financial_advisory_data(self, filename: str = "financial_advisory_clients.csv") -> pd.DataFrame:
        """Load the main financial advisory dataset."""
        df = self.load_csv(filename)
        
        # Convert date columns
        if 'last_session_date' in df.columns:
            df['last_session_date'] = pd.to_datetime(df['last_session_date'], errors='coerce')
        
        # Clean string columns
        string_columns = ['employment_status', 'marital_status', 'preferred_channel', 'primary_goal']
        for col in string_columns:
            if col in df.columns:
                df[col] = df[col].str.strip().str.title()
        
        app_logger.info(f"Financial advisory data loaded and cleaned: {df.shape}")
        return df
    
    def save_processed_data(self, df: pd.DataFrame, filename: str) -> None:
        """Save processed data to file."""
        file_path = self.data_path / filename
        
        try:
            df.to_csv(file_path, index=False)
            app_logger.info(f"Saved {len(df)} records to {filename}")
        except Exception as e:
            raise DataValidationError(f"Error saving data to {filename}: {str(e)}")
    
    def load_model_data(self, model_name: str) -> Dict[str, Any]:
        """Load model-related data (features, targets, etc.)."""
        data_file = self.data_path / f"{model_name}_data.pkl"
        
        if not data_file.exists():
            raise DataValidationError(f"Model data not found: {data_file}")
        
        try:
            with open(data_file, 'rb') as f:
                data = pickle.load(f)
            app_logger.info(f"Loaded model data for {model_name}")
            return data
        except Exception as e:
            raise DataValidationError(f"Error loading model data for {model_name}: {str(e)}")
    
    def save_model_data(self, data: Dict[str, Any], model_name: str) -> None:
        """Save model-related data."""
        data_file = self.data_path / f"{model_name}_data.pkl"
        
        try:
            with open(data_file, 'wb') as f:
                pickle.dump(data, f)
            app_logger.info(f"Saved model data for {model_name}")
        except Exception as e:
            raise DataValidationError(f"Error saving model data for {model_name}: {str(e)}")
    
    def create_sample_data(self, n_samples: int = 1000) -> pd.DataFrame:
        """Create sample financial advisory data for testing."""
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
        }
        
        df = pd.DataFrame(data)
        
        # Generate financial metrics based on demographics
        df['total_debt_usd'] = df['annual_income_usd'] * np.random.uniform(0, 2, n_samples)
        df['monthly_expenses_usd'] = df['annual_income_usd'] / 12 * np.random.uniform(0.3, 0.8, n_samples)
        df['emergency_fund_months'] = np.random.randint(0, 12, n_samples)
        df['investment_portfolio_usd'] = np.maximum(0, df['annual_income_usd'] * np.random.uniform(0, 3, n_samples))
        
        # Goals and preferences
        df['primary_goal'] = np.random.choice([
            'Retirement', 'Emergency Fund', 'Wealth Accumulation', 'Home Purchase',
            'Education', 'Healthcare', 'Estate Planning', 'Travel', 'Business Investment', 'Debt Reduction'
        ], n_samples)
        
        df['time_horizon_years'] = np.random.randint(1, 45, n_samples)
        df['target_amount_usd'] = df['annual_income_usd'] * np.random.uniform(1, 20, n_samples)
        
        # Risk tolerance (correlated with age and income)
        base_risk = 5 - (df['age'] - 40) * 0.05 + np.log1p(df['annual_income_usd']) * 0.1
        df['risk_tolerance_1_10'] = np.clip(base_risk + np.random.normal(0, 1.5, n_samples), 1, 10)
        
        # Trust in institutions (correlated with age)
        base_trust = 5 + (df['age'] - 40) * 0.03
        df['trust_in_institutions_1_10'] = np.clip(base_trust + np.random.normal(0, 1.2, n_samples), 1, 10)
        
        # Communication preferences
        df['preferred_channel'] = np.random.choice(['App', 'Email', 'Phone', 'Chat', 'In-Person'], n_samples)
        df['checkin_frequency'] = np.random.choice(['Monthly', 'Quarterly', 'Biannual', 'Annual'], n_samples)
        
        # Session data
        df['last_session_date'] = pd.date_range(end=datetime.now(), periods=n_samples, freq='D')
        df['session_duration_min'] = np.random.randint(15, 67, n_samples)
        
        # Topics and products (simplified)
        topics = ['budgeting', 'savings strategies', 'risk management', 'investment strategies', 
                 'retirement planning', 'tax optimization', 'estate planning']
        df['topics_discussed'] = [';'.join(np.random.choice(topics, np.random.randint(1, 4))) for _ in range(n_samples)]
        
        products = ['index funds', 'blue-chip stocks', 'corporate bonds', 'ETFs', 'mutual funds', 
                   'traditional IRA', 'Roth IRA', '529 plan']
        df['recommended_products'] = [';'.join(np.random.choice(products, np.random.randint(1, 4))) for _ in range(n_samples)]
        
        # User satisfaction (correlated with risk alignment and trust)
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
        
        app_logger.info(f"Created sample dataset with {n_samples} records")
        return df
    
    def get_data_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Get summary statistics for the dataset."""
        summary = {
            'shape': df.shape,
            'columns': list(df.columns),
            'data_types': df.dtypes.to_dict(),
            'missing_values': df.isnull().sum().to_dict(),
            'numeric_summary': df.describe().to_dict(),
            'categorical_summary': {}
        }
        
        # Add categorical summaries
        for col in df.select_dtypes(include=['object']).columns:
            if col != 'client_id':
                summary['categorical_summary'][col] = {
                    'unique_values': df[col].nunique(),
                    'top_values': df[col].value_counts().head().to_dict()
                }
        
        return summary
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, val_size: float = 0.1, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data into train, validation, and test sets."""
        from sklearn.model_selection import train_test_split
        
        # First split: train+val vs test
        train_val_df, test_df = train_test_split(
            df, test_size=test_size, random_state=random_state, stratify=None
        )
        
        # Second split: train vs val
        relative_val_size = val_size / (1 - test_size)
        train_df, val_df = train_test_split(
            train_val_df, test_size=relative_val_size, random_state=random_state, stratify=None
        )
        
        app_logger.info(f"Data split - Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
        
        return train_df, val_df, test_df
    
    def cache_data(self, key: str, data: Any) -> None:
        """Cache data in memory."""
        self._cached_data[key] = data
    
    def get_cached_data(self, key: str) -> Optional[Any]:
        """Get cached data."""
        return self._cached_data.get(key)
    
    def clear_cache(self) -> None:
        """Clear all cached data."""
        self._cached_data.clear()
