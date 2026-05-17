"""
Iterative reasoning engine for complex financial decision making.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple, Callable
from datetime import datetime
import json
from dataclasses import dataclass
from enum import Enum

from ..utils.config import config, ReasoningConfig
from ..utils.logging import app_logger
from ..utils.exceptions import ReasoningError


class ReasoningStep(Enum):
    """Types of reasoning steps."""
    ANALYSIS = "analysis"
    EVALUATION = "evaluation"
    SYNTHESIS = "synthesis"
    VALIDATION = "validation"
    REFINEMENT = "refinement"


@dataclass
class ReasoningNode:
    """A single reasoning step in the decision chain."""
    step_type: ReasoningStep
    description: str
    input_data: Dict[str, Any]
    output_data: Dict[str, Any]
    confidence: float
    timestamp: datetime
    dependencies: List[str] = None


class IterativeReasoningEngine:
    """Iterative reasoning engine for complex financial decisions."""
    
    def __init__(self):
        self.config = ReasoningConfig()
        self.max_steps = self.config.MAX_REASONING_STEPS
        self.confidence_threshold = self.config.CONFIDENCE_THRESHOLD
        self.reasoning_history = []
        
        app_logger.info("Iterative Reasoning Engine initialized")
    
    def reason_about_client(self, client_data: Dict[str, Any], 
                          predictions: Dict[str, float],
                          explanations: Dict[str, Any]) -> Dict[str, Any]:
        """Perform iterative reasoning about client financial situation."""
        try:
            reasoning_chain = []
            reasoning_nodes = []
            current_confidence = 0.0
            step_count = 0
            
            # Initialize reasoning context
            context = {
                'client_data': client_data,
                'predictions': predictions,
                'explanations': explanations,
                'current_step': 0,
                'confidence_history': []
            }
            
            # Step 1: Analyze Financial Situation
            node = self._analyze_financial_situation(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 1: {node.description}")
            context.update(node.output_data)
            current_confidence = node.confidence
            
            # Step 2: Evaluate Risk Profile
            node = self._evaluate_risk_profile(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 2: {node.description}")
            context.update(node.output_data)
            current_confidence = (current_confidence + node.confidence) / 2
            
            # Step 3: Identify Financial Goals
            node = self._identify_financial_goals(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 3: {node.description}")
            context.update(node.output_data)
            current_confidence = (current_confidence + node.confidence) / 2
            
            # Step 4: Assess Current Portfolio
            node = self._assess_current_portfolio(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 4: {node.description}")
            context.update(node.output_data)
            current_confidence = (current_confidence + node.confidence) / 2
            
            # Step 5: Generate Initial Strategy
            node = self._generate_initial_strategy(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 5: {node.description}")
            context.update(node.output_data)
            current_confidence = (current_confidence + node.confidence) / 2
            
            # Step 6: Validate Strategy Alignment
            node = self._validate_strategy_alignment(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 6: {node.description}")
            context.update(node.output_data)
            current_confidence = (current_confidence + node.confidence) / 2
            
            # Step 7: Refine Recommendations
            node = self._refine_recommendations(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 7: {node.description}")
            context.update(node.output_data)
            current_confidence = (current_confidence + node.confidence) / 2
            
            # Step 8: Final Synthesis
            node = self._final_synthesis(context)
            reasoning_nodes.append(node)
            reasoning_chain.append(f"Step 8: {node.description}")
            context.update(node.output_data)
            current_confidence = (current_confidence + node.confidence) / 2
            
            # Store reasoning history
            self.reasoning_history.append({
                'client_id': client_data.get('client_id', 'unknown'),
                'timestamp': datetime.now().isoformat(),
                'reasoning_nodes': reasoning_nodes,
                'final_confidence': current_confidence,
                'total_steps': len(reasoning_nodes)
            })
            
            app_logger.info(f"Completed {len(reasoning_nodes)} reasoning steps with final confidence: {current_confidence:.2f}")
            
            return {
                'reasoning_steps': reasoning_chain,
                'reasoning_nodes': reasoning_nodes,
                'final_confidence': current_confidence,
                'context': context,
                'recommendations': context.get('final_recommendations', [])
            }
            
        except Exception as e:
            app_logger.error(f"Error in iterative reasoning: {str(e)}")
            raise ReasoningError(f"Iterative reasoning failed: {str(e)}")
    
    def _analyze_financial_situation(self, context: Dict[str, Any]) -> ReasoningNode:
        """Analyze client's current financial situation."""
        try:
            client_data = context['client_data']
            predictions = context['predictions']
            
            # Extract key financial metrics
            age = client_data.get('age', 0)
            income = client_data.get('annual_income_usd', 0)
            debt = client_data.get('total_debt_usd', 0)
            portfolio = client_data.get('investment_portfolio_usd', 0)
            emergency_months = client_data.get('emergency_fund_months', 0)
            
            # Calculate financial health score
            health_score = self._calculate_financial_health_score(client_data)
            
            # Analyze financial stage
            financial_stage = self._determine_financial_stage(age, income, portfolio)
            
            # Identify strengths and weaknesses
            strengths = []
            weaknesses = []
            
            if emergency_months >= 6:
                strengths.append("Strong emergency fund")
            elif emergency_months < 3:
                weaknesses.append("Insufficient emergency fund")
            
            debt_income_ratio = debt / (income + 1e-6)
            if debt_income_ratio < 0.3:
                strengths.append("Manageable debt level")
            elif debt_income_ratio > 0.5:
                weaknesses.append("High debt burden")
            
            if portfolio > 0:
                strengths.append("Existing investment experience")
            else:
                weaknesses.append("No investment experience")
            
            # Calculate confidence based on data completeness and consistency
            confidence = self._calculate_analysis_confidence(client_data, predictions)
            
            output_data = {
                'financial_health_score': health_score,
                'financial_stage': financial_stage,
                'strengths': strengths,
                'weaknesses': weaknesses,
                'debt_income_ratio': debt_income_ratio,
                'emergency_fund_status': 'adequate' if emergency_months >= 3 else 'inadequate'
            }
            
            description = f"Analyzed financial situation: {financial_stage} stage with health score {health_score:.2f}"
            
            return ReasoningNode(
                step_type=ReasoningStep.ANALYSIS,
                description=description,
                input_data={'client_data': client_data, 'predictions': predictions},
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in financial situation analysis: {str(e)}")
            raise ReasoningError(f"Financial situation analysis failed: {str(e)}")
    
    def _evaluate_risk_profile(self, context: Dict[str, Any]) -> ReasoningNode:
        """Evaluate client's risk profile in detail."""
        try:
            client_data = context['client_data']
            predictions = context['predictions']
            financial_health = context.get('financial_health_score', 0.5)
            
            predicted_risk = predictions.get('risk_tolerance', 5)
            trust_level = predictions.get('trust_in_institutions', 5)
            
            # Adjust risk tolerance based on financial health
            adjusted_risk = predicted_risk
            if financial_health < 0.3:
                adjusted_risk = max(1, predicted_risk - 2)
            elif financial_health > 0.8:
                adjusted_risk = min(10, predicted_risk + 1)
            
            # Risk capacity analysis
            risk_capacity = self._calculate_risk_capacity(client_data)
            
            # Risk willingness vs capacity alignment
            alignment_score = self._calculate_risk_alignment(adjusted_risk, risk_capacity)
            
            # Determine appropriate risk profile
            if adjusted_risk <= 3:
                risk_profile = 'conservative'
            elif adjusted_risk <= 7:
                risk_profile = 'moderate'
            else:
                risk_profile = 'aggressive'
            
            # Risk considerations
            considerations = []
            if alignment_score < 0.7:
                considerations.append("Risk tolerance and capacity may be misaligned")
            
            if trust_level < 4:
                considerations.append("Low trust in institutions may affect investment choices")
            
            confidence = min(0.9, alignment_score)
            
            output_data = {
                'predicted_risk_tolerance': predicted_risk,
                'adjusted_risk_tolerance': adjusted_risk,
                'risk_capacity': risk_capacity,
                'risk_profile': risk_profile,
                'alignment_score': alignment_score,
                'trust_level': trust_level,
                'risk_considerations': considerations
            }
            
            description = f"Evaluated risk profile: {risk_profile} with alignment score {alignment_score:.2f}"
            
            return ReasoningNode(
                step_type=ReasoningStep.EVALUATION,
                description=description,
                input_data={'client_data': client_data, 'predictions': predictions},
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in risk profile evaluation: {str(e)}")
            raise ReasoningError(f"Risk profile evaluation failed: {str(e)}")
    
    def _identify_financial_goals(self, context: Dict[str, Any]) -> ReasoningNode:
        """Identify and prioritize financial goals."""
        try:
            client_data = context['client_data']
            risk_profile = context.get('risk_profile', 'moderate')
            
            primary_goal = client_data.get('primary_goal', '').lower()
            time_horizon = client_data.get('time_horizon_years', 0)
            target_amount = client_data.get('target_amount_usd', 0)
            current_portfolio = client_data.get('investment_portfolio_usd', 0)
            
            # Goal analysis
            goal_analysis = self._analyze_goal(primary_goal, time_horizon, target_amount, current_portfolio)
            
            # Identify secondary goals based on profile
            secondary_goals = self._identify_secondary_goals(client_data, risk_profile)
            
            # Goal prioritization
            prioritized_goals = self._prioritize_goals(primary_goal, secondary_goals, goal_analysis)
            
            # Feasibility assessment
            feasibility = self._assess_goal_feasibility(goal_analysis, client_data, risk_profile)
            
            confidence = 0.8 if feasibility['achievable'] else 0.6
            
            output_data = {
                'primary_goal': primary_goal,
                'goal_analysis': goal_analysis,
                'secondary_goals': secondary_goals,
                'prioritized_goals': prioritized_goals,
                'feasibility': feasibility,
                'time_horizon': time_horizon,
                'target_amount': target_amount
            }
            
            description = f"Identified financial goals: {primary_goal} with feasibility {feasibility['score']:.2f}"
            
            return ReasoningNode(
                step_type=ReasoningStep.ANALYSIS,
                description=description,
                input_data={'client_data': client_data, 'risk_profile': risk_profile},
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in financial goals identification: {str(e)}")
            raise ReasoningError(f"Financial goals identification failed: {str(e)}")
    
    def _assess_current_portfolio(self, context: Dict[str, Any]) -> ReasoningNode:
        """Assess current investment portfolio."""
        try:
            client_data = context['client_data']
            risk_profile = context.get('risk_profile', 'moderate')
            
            portfolio_value = client_data.get('investment_portfolio_usd', 0)
            recommended_products = client_data.get('recommended_products', '')
            
            # Portfolio analysis
            portfolio_analysis = {
                'total_value': portfolio_value,
                'diversification_score': self._calculate_diversification_score(recommended_products),
                'risk_alignment': self._assess_portfolio_risk_alignment(recommended_products, risk_profile),
                'complexity': self._assess_portfolio_complexity(recommended_products)
            }
            
            # Identify gaps and opportunities
            gaps = []
            opportunities = []
            
            if portfolio_value == 0:
                gaps.append("No current investments")
                opportunities.append("Start investment journey with diversified portfolio")
            
            if portfolio_analysis['diversification_score'] < 0.5:
                gaps.append("Poor diversification")
                opportunities.append("Improve diversification across asset classes")
            
            if portfolio_analysis['risk_alignment'] < 0.7:
                gaps.append("Portfolio risk misaligned with risk profile")
                opportunities.append("Adjust portfolio to match risk tolerance")
            
            confidence = 0.7 if portfolio_value > 0 else 0.5
            
            output_data = {
                'portfolio_analysis': portfolio_analysis,
                'gaps': gaps,
                'opportunities': opportunities,
                'current_products': recommended_products
            }
            
            description = f"Assessed portfolio: ${portfolio_value:,.2f} with diversification score {portfolio_analysis['diversification_score']:.2f}"
            
            return ReasoningNode(
                step_type=ReasoningStep.EVALUATION,
                description=description,
                input_data={'client_data': client_data, 'risk_profile': risk_profile},
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in portfolio assessment: {str(e)}")
            raise ReasoningError(f"Portfolio assessment failed: {str(e)}")
    
    def _generate_initial_strategy(self, context: Dict[str, Any]) -> ReasoningNode:
        """Generate initial investment strategy."""
        try:
            risk_profile = context.get('risk_profile', 'moderate')
            goal_analysis = context.get('goal_analysis', {})
            portfolio_analysis = context.get('portfolio_analysis', {})
            feasibility = context.get('feasibility', {})
            
            # Strategy components
            strategy = {
                'asset_allocation': self._generate_asset_allocation(risk_profile, goal_analysis),
                'investment_approach': self._determine_investment_approach(risk_profile, goal_analysis),
                'timeline_milestones': self._create_timeline_milestones(goal_analysis),
                'risk_management': self._define_risk_management(risk_profile)
            }
            
            # Strategy validation
            validation_score = self._validate_strategy(strategy, risk_profile, goal_analysis)
            
            confidence = min(0.9, validation_score)
            
            output_data = {
                'strategy': strategy,
                'validation_score': validation_score,
                'strategy_type': f"{risk_profile}_growth" if risk_profile != 'conservative' else "capital_preservation"
            }
            
            description = f"Generated initial {risk_profile} strategy with validation score {validation_score:.2f}"
            
            return ReasoningNode(
                step_type=ReasoningStep.SYNTHESIS,
                description=description,
                input_data=context,
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in strategy generation: {str(e)}")
            raise ReasoningError(f"Strategy generation failed: {str(e)}")
    
    def _validate_strategy_alignment(self, context: Dict[str, Any]) -> ReasoningNode:
        """Validate strategy alignment with client needs."""
        try:
            strategy = context.get('strategy', {})
            risk_profile = context.get('risk_profile', 'moderate')
            goal_analysis = context.get('goal_analysis', {})
            client_data = context.get('client_data', {})
            
            # Alignment checks
            alignments = {
                'risk_alignment': self._check_risk_strategy_alignment(strategy, risk_profile),
                'goal_alignment': self._check_goal_strategy_alignment(strategy, goal_analysis),
                'time_horizon_alignment': self._check_time_horizon_alignment(strategy, goal_analysis),
                'capacity_alignment': self._check_capacity_alignment(strategy, client_data)
            }
            
            # Overall alignment score
            overall_alignment = np.mean(list(alignments.values()))
            
            # Identify issues
            issues = []
            for aspect, score in alignments.items():
                if score < 0.7:
                    issues.append(f"Low {aspect.replace('_', ' ')} alignment")
            
            confidence = overall_alignment
            
            output_data = {
                'alignments': alignments,
                'overall_alignment': overall_alignment,
                'issues': issues,
                'strategy_valid': overall_alignment >= 0.7
            }
            
            description = f"Validated strategy alignment: {overall_alignment:.2f} overall score"
            
            return ReasoningNode(
                step_type=ReasoningStep.VALIDATION,
                description=description,
                input_data=context,
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in strategy validation: {str(e)}")
            raise ReasoningError(f"Strategy validation failed: {str(e)}")
    
    def _refine_recommendations(self, context: Dict[str, Any]) -> ReasoningNode:
        """Refine recommendations based on validation results."""
        try:
            strategy = context.get('strategy', {})
            alignments = context.get('alignments', {})
            issues = context.get('issues', [])
            
            # Refinements needed
            refinements = []
            
            if alignments.get('risk_alignment', 1.0) < 0.7:
                refinements.append("Adjust asset allocation to better match risk profile")
            
            if alignments.get('goal_alignment', 1.0) < 0.7:
                refinements.append("Modify investment approach to better achieve goals")
            
            if alignments.get('capacity_alignment', 1.0) < 0.7:
                refinements.append("Scale strategy to match investment capacity")
            
            # Generate refined recommendations
            refined_recommendations = self._generate_refined_recommendations(strategy, refinements)
            
            confidence = 0.8 if not refinements else 0.7
            
            output_data = {
                'refinements': refinements,
                'refined_recommendations': refined_recommendations,
                'improvement_needed': len(refinements) > 0
            }
            
            description = f"Refined recommendations with {len(refinements)} improvements"
            
            return ReasoningNode(
                step_type=ReasoningStep.REFINEMENT,
                description=description,
                input_data=context,
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in recommendation refinement: {str(e)}")
            raise ReasoningError(f"Recommendation refinement failed: {str(e)}")
    
    def _final_synthesis(self, context: Dict[str, Any]) -> ReasoningNode:
        """Final synthesis of all reasoning steps."""
        try:
            # Collect all insights
            financial_health = context.get('financial_health_score', 0.5)
            risk_profile = context.get('risk_profile', 'moderate')
            goal_feasibility = context.get('feasibility', {}).get('score', 0.5)
            strategy_validation = context.get('validation_score', 0.5)
            overall_alignment = context.get('overall_alignment', 0.5)
            
            # Final confidence calculation
            final_confidence = np.mean([
                financial_health,
                goal_feasibility,
                strategy_validation,
                overall_alignment
            ])
            
            # Generate final recommendations
            final_recommendations = []
            
            # High-level recommendations
            if financial_health < 0.5:
                final_recommendations.append("Focus on improving financial health before aggressive investing")
            
            if goal_feasibility < 0.7:
                final_recommendations.append("Adjust goals or timeline to improve feasibility")
            
            if overall_alignment < 0.7:
                final_recommendations.append("Ensure strategy aligns with risk profile and goals")
            
            # Action items
            action_items = self._generate_action_items(context)
            
            confidence = final_confidence
            
            output_data = {
                'final_confidence': final_confidence,
                'final_recommendations': final_recommendations,
                'action_items': action_items,
                'readiness_score': self._calculate_readiness_score(context)
            }
            
            description = f"Final synthesis: Confidence {final_confidence:.2f}, {len(final_recommendations)} recommendations"
            
            return ReasoningNode(
                step_type=ReasoningStep.SYNTHESIS,
                description=description,
                input_data=context,
                output_data=output_data,
                confidence=confidence,
                timestamp=datetime.now()
            )
            
        except Exception as e:
            app_logger.error(f"Error in final synthesis: {str(e)}")
            raise ReasoningError(f"Final synthesis failed: {str(e)}")
    
    # Helper methods (simplified implementations)
    def _calculate_financial_health_score(self, client_data: Dict[str, Any]) -> float:
        """Calculate overall financial health score."""
        score = 0.5
        
        # Emergency fund
        emergency_months = client_data.get('emergency_fund_months', 0)
        if emergency_months >= 6:
            score += 0.2
        elif emergency_months >= 3:
            score += 0.1
        
        # Debt ratio
        debt_income_ratio = client_data.get('debt_income_ratio', 0)
        if debt_income_ratio < 0.3:
            score += 0.2
        elif debt_income_ratio < 0.5:
            score += 0.1
        
        # Savings rate
        savings_rate = client_data.get('savings_rate', 0)
        if savings_rate > 0.2:
            score += 0.1
        
        return min(1.0, score)
    
    def _determine_financial_stage(self, age: int, income: float, portfolio: float) -> str:
        """Determine financial life stage."""
        if age < 30:
            return "early_career"
        elif age < 45:
            return "mid_career"
        elif age < 60:
            return "late_career"
        else:
            return "retirement"
    
    def _calculate_analysis_confidence(self, client_data: Dict[str, Any], predictions: Dict[str, float]) -> float:
        """Calculate confidence in analysis based on data quality."""
        confidence = 0.8
        
        # Check data completeness
        required_fields = ['age', 'annual_income_usd', 'total_debt_usd', 'emergency_fund_months']
        missing_fields = [field for field in required_fields if client_data.get(field) is None]
        confidence -= len(missing_fields) * 0.1
        
        # Check prediction confidence
        if predictions:
            avg_prediction = np.mean(list(predictions.values()))
            if 1 <= avg_prediction <= 10:  # Reasonable range
                confidence += 0.1
        
        return max(0.3, min(1.0, confidence))
    
    def _calculate_risk_capacity(self, client_data: Dict[str, Any]) -> float:
        """Calculate risk capacity based on financial situation."""
        capacity = 5.0  # Base capacity
        
        # Age adjustment
        age = client_data.get('age', 50)
        if age < 30:
            capacity += 2
        elif age > 60:
            capacity -= 2
        
        # Income adjustment
        income = client_data.get('annual_income_usd', 0)
        if income > 100000:
            capacity += 1
        elif income < 30000:
            capacity -= 2
        
        # Emergency fund adjustment
        emergency_months = client_data.get('emergency_fund_months', 0)
        if emergency_months >= 6:
            capacity += 1
        elif emergency_months < 3:
            capacity -= 1
        
        return max(1, min(10, capacity))
    
    def _calculate_risk_alignment(self, risk_tolerance: float, risk_capacity: float) -> float:
        """Calculate alignment between risk tolerance and capacity."""
        difference = abs(risk_tolerance - risk_capacity)
        return max(0, 1 - difference / 10)
    
    def _analyze_goal(self, goal: str, time_horizon: int, target_amount: float, current_portfolio: float) -> Dict[str, Any]:
        """Analyze financial goal."""
        return {
            'goal_type': goal,
            'time_horizon': time_horizon,
            'target_amount': target_amount,
            'current_portfolio': current_portfolio,
            'gap': max(0, target_amount - current_portfolio),
            'monthly_required': target_amount / (time_horizon * 12) if time_horizon > 0 else 0
        }
    
    def _identify_secondary_goals(self, client_data: Dict[str, Any], risk_profile: str) -> List[str]:
        """Identify secondary financial goals."""
        goals = []
        
        age = client_data.get('age', 50)
        dependents = client_data.get('dependents_count', 0)
        
        if dependents > 0:
            goals.append("education_funding")
        
        if age < 50:
            goals.append("wealth_accumulation")
        
        if age > 40:
            goals.append("retirement_planning")
        
        goals.append("emergency_fund")
        
        return goals
    
    def _prioritize_goals(self, primary: str, secondary: List[str], analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Prioritize financial goals."""
        prioritized = [{'goal': primary, 'priority': 1, 'analysis': analysis}]
        
        for i, goal in enumerate(secondary, 2):
            prioritized.append({'goal': goal, 'priority': i, 'analysis': {}})
        
        return prioritized
    
    def _assess_goal_feasibility(self, goal_analysis: Dict[str, Any], client_data: Dict[str, Any], risk_profile: str) -> Dict[str, Any]:
        """Assess feasibility of financial goals."""
        gap = goal_analysis.get('gap', 0)
        time_horizon = goal_analysis.get('time_horizon', 0)
        income = client_data.get('annual_income_usd', 0)
        
        # Simple feasibility calculation
        if time_horizon == 0:
            feasible = False
            score = 0.0
        elif gap == 0:
            feasible = True
            score = 1.0
        else:
            annual_savings_needed = gap / time_horizon
            feasible = annual_savings_needed < (income * 0.3)  # Can save up to 30% of income
            score = min(1.0, (income * 0.3) / annual_savings_needed) if annual_savings_needed > 0 else 1.0
        
        return {
            'feasible': feasible,
            'score': score,
            'annual_savings_needed': gap / time_horizon if time_horizon > 0 else 0
        }
    
    def _calculate_diversification_score(self, products: str) -> float:
        """Calculate portfolio diversification score."""
        if not products:
            return 0.0
        
        product_list = [p.strip().lower() for p in products.split(';')]
        unique_categories = set()
        
        for product in product_list:
            if 'stock' in product or 'equity' in product:
                unique_categories.add('equities')
            elif 'bond' in product:
                unique_categories.add('bonds')
            elif 'fund' in product:
                unique_categories.add('funds')
            elif 'ira' in product or '401k' in product:
                unique_categories.add('retirement')
        
        return min(1.0, len(unique_categories) / 4)
    
    def _assess_portfolio_risk_alignment(self, products: str, risk_profile: str) -> float:
        """Assess if portfolio risk aligns with risk profile."""
        if not products:
            return 0.5
        
        product_list = [p.strip().lower() for p in products.split(';')]
        
        # Count high-risk products
        high_risk_products = ['options', 'futures', 'cryptocurrency', 'penny_stock']
        high_risk_count = sum(1 for product in product_list if any(risk in product for risk in high_risk_products))
        
        if risk_profile == 'conservative' and high_risk_count > 0:
            return 0.3
        elif risk_profile == 'aggressive' and high_risk_count == 0:
            return 0.6
        else:
            return 0.8
    
    def _assess_portfolio_complexity(self, products: str) -> str:
        """Assess portfolio complexity."""
        if not products:
            return 'simple'
        
        product_list = [p.strip().lower() for p in products.split(';')]
        
        complex_products = ['options', 'derivatives', 'structured_products']
        complex_count = sum(1 for product in product_list if any(complex in product for complex in complex_products))
        
        if complex_count > 0:
            return 'complex'
        elif len(product_list) > 5:
            return 'moderate'
        else:
            return 'simple'
    
    def _generate_asset_allocation(self, risk_profile: str, goal_analysis: Dict[str, Any]) -> Dict[str, float]:
        """Generate asset allocation based on risk profile."""
        if risk_profile == 'conservative':
            return {'stocks': 0.3, 'bonds': 0.5, 'cash': 0.2, 'alternatives': 0.0}
        elif risk_profile == 'moderate':
            return {'stocks': 0.6, 'bonds': 0.3, 'cash': 0.1, 'alternatives': 0.0}
        else:  # aggressive
            return {'stocks': 0.8, 'bonds': 0.1, 'cash': 0.05, 'alternatives': 0.05}
    
    def _determine_investment_approach(self, risk_profile: str, goal_analysis: Dict[str, Any]) -> str:
        """Determine investment approach."""
        time_horizon = goal_analysis.get('time_horizon', 0)
        
        if time_horizon < 3:
            return 'capital_preservation'
        elif time_horizon < 10:
            return 'balanced_growth'
        else:
            return 'growth_oriented' if risk_profile != 'conservative' else 'conservative_growth'
    
    def _create_timeline_milestones(self, goal_analysis: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create timeline milestones for goal achievement."""
        time_horizon = goal_analysis.get('time_horizon', 0)
        milestones = []
        
        if time_horizon > 0:
            milestone_intervals = max(1, time_horizon // 5)
            for i in range(milestone_intervals, time_horizon + 1, milestone_intervals):
                milestones.append({
                    'year': i,
                    'description': f"Year {i} checkpoint",
                    'target_progress': i / time_horizon
                })
        
        return milestones
    
    def _define_risk_management(self, risk_profile: str) -> Dict[str, Any]:
        """Define risk management strategy."""
        return {
            'stop_loss': 0.15 if risk_profile == 'aggressive' else 0.10,
            'rebalancing_frequency': 'quarterly' if risk_profile != 'conservative' else 'semi_annual',
            'diversification_target': 0.8,
            'emergency_fund_target': 6 if risk_profile == 'conservative' else 3
        }
    
    def _validate_strategy(self, strategy: Dict[str, Any], risk_profile: str, goal_analysis: Dict[str, Any]) -> float:
        """Validate strategy against requirements."""
        score = 0.8
        
        # Check asset allocation
        allocation = strategy.get('asset_allocation', {})
        if allocation:
            stock_weight = allocation.get('stocks', 0)
            if risk_profile == 'conservative' and stock_weight > 0.4:
                score -= 0.2
            elif risk_profile == 'aggressive' and stock_weight < 0.6:
                score -= 0.2
        
        return max(0.3, min(1.0, score))
    
    def _check_risk_strategy_alignment(self, strategy: Dict[str, Any], risk_profile: str) -> float:
        """Check if strategy aligns with risk profile."""
        allocation = strategy.get('asset_allocation', {})
        stock_weight = allocation.get('stocks', 0)
        
        if risk_profile == 'conservative':
            return max(0, 1 - abs(stock_weight - 0.3))
        elif risk_profile == 'moderate':
            return max(0, 1 - abs(stock_weight - 0.6))
        else:  # aggressive
            return max(0, 1 - abs(stock_weight - 0.8))
    
    def _check_goal_strategy_alignment(self, strategy: Dict[str, Any], goal_analysis: Dict[str, Any]) -> float:
        """Check if strategy aligns with goals."""
        approach = strategy.get('investment_approach', '')
        time_horizon = goal_analysis.get('time_horizon', 0)
        
        if time_horizon < 3 and 'growth' in approach:
            return 0.6
        elif time_horizon > 10 and 'preservation' in approach:
            return 0.6
        else:
            return 0.8
    
    def _check_time_horizon_alignment(self, strategy: Dict[str, Any], goal_analysis: Dict[str, Any]) -> float:
        """Check if strategy timeline aligns with goal timeline."""
        milestones = strategy.get('timeline_milestones', [])
        time_horizon = goal_analysis.get('time_horizon', 0)
        
        if not milestones:
            return 0.7
        
        last_milestone = max(milestones, key=lambda x: x.get('year', 0))
        if abs(last_milestone.get('year', 0) - time_horizon) <= 1:
            return 0.9
        else:
            return 0.7
    
    def _check_capacity_alignment(self, strategy: Dict[str, Any], client_data: Dict[str, Any]) -> float:
        """Check if strategy aligns with client's financial capacity."""
        income = client_data.get('annual_income_usd', 0)
        portfolio = client_data.get('investment_portfolio_usd', 0)
        
        # Simple capacity check
        if portfolio > 0 and income > 0:
            portfolio_income_ratio = portfolio / income
            if portfolio_income_ratio > 5:  # Portfolio is large relative to income
                return 0.8
            elif portfolio_income_ratio > 1:
                return 0.9
            else:
                return 0.7
        else:
            return 0.5
    
    def _generate_refined_recommendations(self, strategy: Dict[str, Any], refinements: List[str]) -> List[str]:
        """Generate refined recommendations based on identified issues."""
        recommendations = []
        
        for refinement in refinements:
            if 'risk' in refinement.lower():
                recommendations.append("Adjust asset allocation to better match risk tolerance")
            elif 'goal' in refinement.lower():
                recommendations.append("Modify investment approach to better achieve financial goals")
            elif 'capacity' in refinement.lower():
                recommendations.append("Scale investment strategy to match financial capacity")
        
        return recommendations
    
    def _generate_action_items(self, context: Dict[str, Any]) -> List[str]:
        """Generate specific action items for the client."""
        action_items = []
        
        financial_health = context.get('financial_health_score', 0.5)
        if financial_health < 0.5:
            action_items.append("Build emergency fund to cover 3-6 months of expenses")
            action_items.append("Reduce high-interest debt before aggressive investing")
        
        risk_profile = context.get('risk_profile', 'moderate')
        action_items.append(f"Implement {risk_profile} investment portfolio")
        
        goal_analysis = context.get('goal_analysis', {})
        if goal_analysis.get('gap', 0) > 0:
            action_items.append(f"Save ${goal_analysis.get('monthly_required', 0):.2f} monthly to reach goal")
        
        return action_items
    
    def _calculate_readiness_score(self, context: Dict[str, Any]) -> float:
        """Calculate client's readiness for investing."""
        financial_health = context.get('financial_health_score', 0.5)
        goal_feasibility = context.get('feasibility', {}).get('score', 0.5)
        overall_alignment = context.get('overall_alignment', 0.5)
        
        return np.mean([financial_health, goal_feasibility, overall_alignment])
    
    def get_reasoning_history(self, client_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get reasoning history for a client or all clients."""
        if client_id:
            return [h for h in self.reasoning_history if h.get('client_id') == client_id]
        return self.reasoning_history
    
    def clear_reasoning_history(self) -> None:
        """Clear reasoning history."""
        self.reasoning_history.clear()
        app_logger.info("Reasoning history cleared")
