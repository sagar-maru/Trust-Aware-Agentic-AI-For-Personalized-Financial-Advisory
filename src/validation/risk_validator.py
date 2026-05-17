"""
Risk alignment validation module for financial advisory recommendations.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
import json

from ..utils.config import config, RiskValidationConfig
from ..utils.logging import app_logger
from ..utils.exceptions import RiskValidationError


class RiskValidator:
    """Risk alignment and compliance validator for financial advisory."""
    
    def __init__(self):
        self.risk_config = RiskValidationConfig()
        self.compliance_rules = self.risk_config.COMPLIANCE_RULES
        self.risk_thresholds = self.risk_config.RISK_THRESHOLDS
        self.fairness_thresholds = self.risk_config.FAIRNESS_THRESHOLDS
        
        app_logger.info("Risk Validator initialized")
    
    def validate_client_profile(self, client_data: Dict[str, Any], 
                              predicted_risk_tolerance: float) -> Dict[str, Any]:
        """Validate client profile against risk tolerance and compliance rules."""
        try:
            validation_result = {
                'alignment_score': 0.0,
                'warnings': [],
                'errors': [],
                'recommendations': [],
                'compliance_status': 'compliant',
                'risk_profile': self._determine_risk_profile(predicted_risk_tolerance),
                'validation_timestamp': datetime.now().isoformat()
            }
            
            # 1. Risk tolerance validation
            risk_validation = self._validate_risk_tolerance(client_data, predicted_risk_tolerance)
            validation_result.update(risk_validation)
            
            # 2. Financial health validation
            health_validation = self._validate_financial_health(client_data)
            validation_result.update(health_validation)
            
            # 3. Compliance validation
            compliance_validation = self._validate_compliance(client_data)
            validation_result.update(compliance_validation)
            
            # 4. Suitability validation
            suitability_validation = self._validate_suitability(client_data, predicted_risk_tolerance)
            validation_result.update(suitability_validation)
            
            # 5. Calculate overall alignment score
            validation_result['alignment_score'] = self._calculate_alignment_score(validation_result)
            
            # 6. Generate recommendations
            validation_result['recommendations'] = self._generate_validation_recommendations(validation_result)
            
            app_logger.info(f"Risk validation completed for client {client_data.get('client_id', 'unknown')}")
            
            return validation_result
            
        except Exception as e:
            app_logger.error(f"Error in risk validation: {str(e)}")
            raise RiskValidationError(f"Risk validation failed: {str(e)}")
    
    def _determine_risk_profile(self, risk_tolerance: float) -> str:
        """Determine risk profile category."""
        if risk_tolerance <= 3:
            return 'conservative'
        elif risk_tolerance <= 7:
            return 'moderate'
        else:
            return 'aggressive'
    
    def _validate_risk_tolerance(self, client_data: Dict[str, Any], 
                               predicted_risk_tolerance: float) -> Dict[str, Any]:
        """Validate risk tolerance against client characteristics."""
        warnings = []
        errors = []
        
        # Age-based validation
        age = client_data.get('age', 0)
        if age > 60 and predicted_risk_tolerance > 7:
            warnings.append("High risk tolerance may be inappropriate for clients over 60")
        
        if age < 30 and predicted_risk_tolerance < 3:
            warnings.append("Very low risk tolerance may limit growth potential for young clients")
        
        # Income-based validation
        annual_income = client_data.get('annual_income_usd', 0)
        if annual_income < 30000 and predicted_risk_tolerance > 8:
            warnings.append("High risk tolerance may be unsustainable with low income")
        
        # Dependents-based validation
        dependents = client_data.get('dependents_count', 0)
        if dependents > 2 and predicted_risk_tolerance > 7:
            warnings.append("High risk tolerance may be inappropriate with multiple dependents")
        
        # Emergency fund validation
        emergency_months = client_data.get('emergency_fund_months', 0)
        if emergency_months < 3 and predicted_risk_tolerance > 6:
            warnings.append("Inadequate emergency fund for high risk tolerance")
        
        return {
            'risk_tolerance_warnings': warnings,
            'risk_tolerance_errors': errors,
            'predicted_risk_tolerance': predicted_risk_tolerance,
            'age_risk_alignment': self._check_age_risk_alignment(age, predicted_risk_tolerance),
            'income_risk_alignment': self._check_income_risk_alignment(annual_income, predicted_risk_tolerance)
        }
    
    def _validate_financial_health(self, client_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate overall financial health."""
        warnings = []
        errors = []
        
        # Debt-to-income ratio
        debt_income_ratio = client_data.get('debt_income_ratio', 0)
        if debt_income_ratio > self.compliance_rules['max_debt_to_income_ratio']:
            errors.append(f"Debt-to-income ratio ({debt_income_ratio:.2f}) exceeds regulatory limit")
        elif debt_income_ratio > 0.3:
            warnings.append(f"High debt-to-income ratio ({debt_income_ratio:.2f}) may limit investment capacity")
        
        # Emergency fund
        emergency_months = client_data.get('emergency_fund_months', 0)
        if emergency_months < self.compliance_rules['min_emergency_fund_months']:
            errors.append(f"Insufficient emergency fund ({emergency_months} months)")
        
        # Credit score
        credit_score = client_data.get('credit_score', 0)
        if credit_score < self.compliance_rules['min_credit_score']:
            warnings.append(f"Low credit score ({credit_score}) may affect financing options")
        
        # Savings rate
        savings_rate = client_data.get('savings_rate', 0)
        if savings_rate < 0.1:
            warnings.append(f"Low savings rate ({savings_rate:.2%}) may impact long-term goals")
        
        return {
            'financial_health_warnings': warnings,
            'financial_health_errors': errors,
            'debt_income_ratio': debt_income_ratio,
            'emergency_fund_status': 'adequate' if emergency_months >= 3 else 'inadequate',
            'credit_score_status': 'good' if credit_score >= 700 else 'fair' if credit_score >= 600 else 'poor'
        }
    
    def _validate_compliance(self, client_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate against regulatory compliance rules."""
        warnings = []
        errors = []
        compliance_status = 'compliant'
        
        # Check portfolio volatility (if available)
        portfolio_value = client_data.get('investment_portfolio_usd', 0)
        if portfolio_value > 0:
            # Simplified volatility check - in production use actual portfolio analysis
            estimated_volatility = self._estimate_portfolio_volatility(client_data)
            if estimated_volatility > self.compliance_rules['max_portfolio_volatility']:
                warnings.append(f"High portfolio volatility estimated ({estimated_volatility:.2%})")
        
        # Check suitability of recommended products
        recommended_products = client_data.get('recommended_products', '')
        if recommended_products:
            product_suitability = self._check_product_suitability(recommended_products, client_data)
            if not product_suitability['suitable']:
                warnings.extend(product_suitability['warnings'])
        
        # Check for concentration risk
        concentration_risk = self._check_concentration_risk(client_data)
        if concentration_risk > 0.5:
            warnings.append(f"High concentration risk ({concentration_risk:.2%}) detected")
        
        if errors:
            compliance_status = 'non_compliant'
        elif warnings:
            compliance_status = 'partially_compliant'
        
        return {
            'compliance_warnings': warnings,
            'compliance_errors': errors,
            'compliance_status': compliance_status,
            'estimated_volatility': estimated_volatility if portfolio_value > 0 else 0.0,
            'concentration_risk': concentration_risk
        }
    
    def _validate_suitability(self, client_data: Dict[str, Any], 
                            predicted_risk_tolerance: float) -> Dict[str, Any]:
        """Validate suitability of investment approach."""
        warnings = []
        
        # Time horizon vs risk tolerance
        time_horizon = client_data.get('time_horizon_years', 0)
        if time_horizon < 5 and predicted_risk_tolerance > 7:
            warnings.append("High risk tolerance may be inappropriate for short time horizons")
        
        if time_horizon > 20 and predicted_risk_tolerance < 3:
            warnings.append("Very low risk tolerance may underperform for long time horizons")
        
        # Goal vs risk alignment
        primary_goal = client_data.get('primary_goal', '').lower()
        if 'emergency' in primary_goal and predicted_risk_tolerance > 5:
            warnings.append("High risk tolerance inappropriate for emergency fund goals")
        
        if 'retirement' in primary_goal and predicted_risk_tolerance < 4:
            warnings.append("Low risk tolerance may not achieve retirement goals")
        
        # Portfolio size vs risk
        portfolio_value = client_data.get('investment_portfolio_usd', 0)
        if portfolio_value > 500000 and predicted_risk_tolerance > 8:
            warnings.append("Very high risk tolerance with large portfolio may need diversification")
        
        return {
            'suitability_warnings': warnings,
            'time_horizon_risk_alignment': self._check_time_horizon_risk_alignment(time_horizon, predicted_risk_tolerance),
            'goal_risk_alignment': self._check_goal_risk_alignment(primary_goal, predicted_risk_tolerance)
        }
    
    def _check_age_risk_alignment(self, age: int, risk_tolerance: float) -> str:
        """Check alignment between age and risk tolerance."""
        if age < 30:
            return 'aligned' if risk_tolerance >= 4 else 'conservative'
        elif age < 50:
            return 'aligned' if 3 <= risk_tolerance <= 8 else 'misaligned'
        elif age < 65:
            return 'aligned' if 2 <= risk_tolerance <= 6 else 'misaligned'
        else:
            return 'aligned' if risk_tolerance <= 5 else 'aggressive'
    
    def _check_income_risk_alignment(self, income: float, risk_tolerance: float) -> str:
        """Check alignment between income and risk tolerance."""
        if income < 30000:
            return 'aligned' if risk_tolerance <= 5 else 'aggressive'
        elif income < 75000:
            return 'aligned' if 3 <= risk_tolerance <= 7 else 'misaligned'
        elif income < 150000:
            return 'aligned' if 4 <= risk_tolerance <= 8 else 'misaligned'
        else:
            return 'aligned' if risk_tolerance >= 5 else 'conservative'
    
    def _check_time_horizon_risk_alignment(self, time_horizon: int, risk_tolerance: float) -> str:
        """Check alignment between time horizon and risk tolerance."""
        if time_horizon < 3:
            return 'aligned' if risk_tolerance <= 3 else 'aggressive'
        elif time_horizon < 7:
            return 'aligned' if 3 <= risk_tolerance <= 6 else 'misaligned'
        elif time_horizon < 15:
            return 'aligned' if 4 <= risk_tolerance <= 7 else 'misaligned'
        else:
            return 'aligned' if risk_tolerance >= 5 else 'conservative'
    
    def _check_goal_risk_alignment(self, goal: str, risk_tolerance: float) -> str:
        """Check alignment between financial goal and risk tolerance."""
        goal_lower = goal.lower()
        
        if 'emergency' in goal_lower:
            return 'aligned' if risk_tolerance <= 2 else 'inappropriate'
        elif 'retirement' in goal_lower:
            return 'aligned' if 4 <= risk_tolerance <= 8 else 'suboptimal'
        elif 'wealth' in goal_lower or 'accumulation' in goal_lower:
            return 'aligned' if risk_tolerance >= 6 else 'conservative'
        elif 'education' in goal_lower or 'home' in goal_lower:
            return 'aligned' if 3 <= risk_tolerance <= 6 else 'misaligned'
        else:
            return 'neutral'
    
    def _estimate_portfolio_volatility(self, client_data: Dict[str, Any]) -> float:
        """Estimate portfolio volatility based on client data."""
        # Simplified estimation - in production use actual portfolio analysis
        risk_tolerance = client_data.get('risk_tolerance_1_10', 5)
        
        # Base volatility by risk tolerance
        base_volatility = 0.05 + (risk_tolerance / 10) * 0.15
        
        # Adjust for age (older clients typically have lower volatility)
        age = client_data.get('age', 50)
        age_adjustment = max(0, (age - 50) * 0.001)
        
        return base_volatility - age_adjustment
    
    def _check_product_suitability(self, products: str, client_data: Dict[str, Any]) -> Dict[str, Any]:
        """Check suitability of recommended products."""
        warnings = []
        suitable = True
        
        product_list = [p.strip().lower() for p in products.split(';')]
        
        # Check for complex products with inexperienced investors
        if 'options' in product_list or 'derivatives' in product_list:
            portfolio_value = client_data.get('investment_portfolio_usd', 0)
            if portfolio_value < 100000:
                warnings.append("Complex products may be unsuitable for smaller portfolios")
                suitable = False
        
        # Check for high-fee products
        high_fee_products = ['annuity', 'whole life', 'loaded mutual fund']
        for product in high_fee_products:
            if product in product_list:
                warnings.append(f"High-fee product ({product}) may impact returns")
        
        return {
            'suitable': suitable,
            'warnings': warnings,
            'product_complexity': 'high' if 'options' in product_list or 'derivatives' in product_list else 'medium'
        }
    
    def _check_concentration_risk(self, client_data: Dict[str, Any]) -> float:
        """Check for concentration risk in portfolio."""
        # Simplified calculation - in production use actual portfolio analysis
        portfolio_value = client_data.get('investment_portfolio_usd', 0)
        
        if portfolio_value == 0:
            return 0.0
        
        # Assume some concentration based on portfolio size
        if portfolio_value < 50000:
            return 0.7  # High concentration in small portfolios
        elif portfolio_value < 200000:
            return 0.5  # Medium concentration
        else:
            return 0.3  # Lower concentration in larger portfolios
    
    def _calculate_alignment_score(self, validation_result: Dict[str, Any]) -> float:
        """Calculate overall risk alignment score."""
        score = 1.0
        
        # Deduct points for warnings
        all_warnings = []
        for key in validation_result:
            if key.endswith('_warnings'):
                all_warnings.extend(validation_result[key])
        
        score -= len(all_warnings) * 0.1
        
        # Deduct points for errors
        all_errors = []
        for key in validation_result:
            if key.endswith('_errors'):
                all_errors.extend(validation_result[key])
        
        score -= len(all_errors) * 0.3
        
        # Ensure score is between 0 and 1
        return max(0, min(1, score))
    
    def _generate_validation_recommendations(self, validation_result: Dict[str, Any]) -> List[str]:
        """Generate recommendations based on validation results."""
        recommendations = []
        
        # Risk tolerance recommendations
        if validation_result.get('risk_tolerance_warnings'):
            recommendations.append("Review risk tolerance assessment with client")
        
        # Financial health recommendations
        if validation_result.get('financial_health_warnings'):
            recommendations.append("Address financial health concerns before aggressive investing")
        
        # Compliance recommendations
        if validation_result.get('compliance_warnings'):
            recommendations.append("Ensure all recommendations comply with regulatory requirements")
        
        # Suitability recommendations
        if validation_result.get('suitability_warnings'):
            recommendations.append("Align investment strategy with client's time horizon and goals")
        
        # Emergency fund recommendations
        if validation_result.get('emergency_fund_status') == 'inadequate':
            recommendations.append("Prioritize building emergency fund before aggressive investing")
        
        # General recommendations
        alignment_score = validation_result.get('alignment_score', 0)
        if alignment_score < 0.7:
            recommendations.append("Comprehensive financial planning review recommended")
        
        return recommendations
    
    def validate_recommendation_set(self, recommendations: List[Dict[str, Any]], 
                                  client_data: Dict[str, Any]) -> Dict[str, Any]:
        """Validate a set of recommendations against client profile."""
        try:
            validation_results = []
            
            for rec in recommendations:
                result = {
                    'recommendation_id': rec.get('id', 'unknown'),
                    'suitable': True,
                    'warnings': [],
                    'risk_level': rec.get('risk_level', 'medium')
                }
                
                # Validate individual recommendation
                risk_level = rec.get('risk_level', 'medium').lower()
                client_risk_profile = self._determine_risk_profile(
                    client_data.get('risk_tolerance_1_10', 5)
                )
                
                # Check risk level alignment
                if risk_level == 'high' and client_risk_profile == 'conservative':
                    result['warnings'].append("High-risk recommendation for conservative client")
                    result['suitable'] = False
                elif risk_level == 'low' and client_risk_profile == 'aggressive':
                    result['warnings'].append("Low-risk recommendation for aggressive client")
                
                validation_results.append(result)
            
            # Overall validation summary
            suitable_count = sum(1 for r in validation_results if r['suitable'])
            total_warnings = sum(len(r['warnings']) for r in validation_results)
            
            return {
                'individual_validations': validation_results,
                'overall_suitability': suitable_count / len(recommendations),
                'total_warnings': total_warnings,
                'validation_passed': suitable_count == len(recommendations)
            }
            
        except Exception as e:
            app_logger.error(f"Error validating recommendation set: {str(e)}")
            raise RiskValidationError(f"Recommendation validation failed: {str(e)}")
