"""
Main LangGraph-based Trust-Aware Financial Advisor agent.
"""

from typing import Dict, List, Any, Optional, TypedDict, Annotated
from datetime import datetime
import json
from dataclasses import dataclass

from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ..data.data_loader import FinancialDataLoader
from ..data.preprocessor import FinancialDataPreprocessor
from ..models.prediction_models import PredictionModels
from ..explainability.shap_explainer import SHAPExplainer
from ..explainability.lime_explainer import LIMEExplainer
from ..validation.risk_validator import RiskValidator
from ..reasoning.iterative_engine import IterativeReasoningEngine
from ..utils.config import config
from ..utils.logging import AgentLogger, app_logger
from ..utils.exceptions import AgentExecutionError


class AdvisorState(TypedDict):
    """State for the financial advisor agent."""
    
    # Client information
    client_id: str
    client_data: Dict[str, Any]
    
    # Predictions
    risk_tolerance: Optional[float]
    trust_in_institutions: Optional[float]
    user_satisfaction: Optional[float]
    
    # Uncertainty estimates
    uncertainty_estimates: Dict[str, Any]
    
    # Explanations
    explanations: Dict[str, Any]
    
    # Risk validation
    risk_validation: Dict[str, Any]
    
    # Recommendations
    recommendations: List[Dict[str, Any]]
    
    # Reasoning chain
    reasoning_steps: List[str]
    
    # Metadata
    timestamp: str
    confidence_score: float
    
    # Messages for LangGraph
    messages: Annotated[List, "messages"]


@dataclass
class ClientProfile:
    """Client profile data structure."""
    client_id: str
    age: int
    employment_status: str
    annual_income_usd: float
    marital_status: str
    dependents_count: int
    credit_score: Optional[float]
    total_debt_usd: float
    monthly_expenses_usd: float
    emergency_fund_months: int
    investment_portfolio_usd: float
    primary_goal: str
    time_horizon_years: int
    target_amount_usd: float
    preferred_channel: str
    checkin_frequency: str
    session_duration_min: int
    topics_discussed: str
    recommended_products: str


class TrustAwareFinancialAdvisor:
    """Trust-Aware Financial Advisor using LangGraph."""
    
    def __init__(self, model_name: str = "gpt-4o-mini"):
        self.model_name = model_name
        self.llm = ChatOpenAI(model=model_name, temperature=0.1)
        
        # Initialize components
        self.data_loader = FinancialDataLoader()
        self.preprocessor = FinancialDataPreprocessor()
        self.prediction_models = PredictionModels()
        self.shap_explainer = SHAPExplainer()
        self.lime_explainer = LIMEExplainer()
        self.risk_validator = RiskValidator()
        self.reasoning_engine = IterativeReasoningEngine()
        
        # Agent logger
        self.agent_logger = AgentLogger("FinancialAdvisor")
        
        # Build the LangGraph
        self.graph = self._build_graph()
        
        # Memory for conversation history
        self.memory = MemorySaver()
        
        app_logger.info("Trust-Aware Financial Advisor initialized")
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AdvisorState)
        
        # Add nodes
        workflow.add_node("data_processing", self._process_client_data)
        workflow.add_node("predictions", self._make_predictions)
        workflow.add_node("uncertainty_estimation", self._estimate_uncertainty)
        workflow.add_node("explainability", self._generate_explanations)
        workflow.add_node("risk_validation", self._validate_risk_alignment)
        workflow.add_node("iterative_reasoning", self._perform_iterative_reasoning)
        workflow.add_node("recommendation_generation", self._generate_recommendations)
        workflow.add_node("final_synthesis", self._synthesize_results)
        
        # Add edges
        workflow.set_entry_point("data_processing")
        workflow.add_edge("data_processing", "predictions")
        workflow.add_edge("predictions", "uncertainty_estimation")
        workflow.add_edge("uncertainty_estimation", "explainability")
        workflow.add_edge("explainability", "risk_validation")
        workflow.add_edge("risk_validation", "iterative_reasoning")
        workflow.add_edge("iterative_reasoning", "recommendation_generation")
        workflow.add_edge("recommendation_generation", "final_synthesis")
        workflow.add_edge("final_synthesis", END)
        
        # Compile the graph
        return workflow.compile(checkpointer=self.memory)
    
    async def get_comprehensive_advice(self, client_data: Dict[str, Any]) -> Dict[str, Any]:
        """Get comprehensive financial advice with all trust-aware components."""
        try:
            # Initialize state
            initial_state = AdvisorState(
                client_id=client_data.get('client_id', 'unknown'),
                client_data=client_data,
                risk_tolerance=None,
                trust_in_institutions=None,
                user_satisfaction=None,
                uncertainty_estimates={},
                explanations={},
                risk_validation={},
                recommendations=[],
                reasoning_steps=[],
                timestamp=datetime.now().isoformat(),
                confidence_score=0.0,
                messages=[
                    SystemMessage(content="You are a trust-aware financial advisor AI assistant.")
                ]
            )
            
            # Run the workflow
            config = {"configurable": {"thread_id": client_data.get('client_id', 'default')}}
            final_state = await self.graph.ainvoke(initial_state, config)
            
            # Log the complete decision
            self.agent_logger.log_decision(
                final_state['client_id'],
                {
                    'risk_tolerance': final_state['risk_tolerance'],
                    'trust_in_institutions': final_state['trust_in_institutions'],
                    'user_satisfaction': final_state['user_satisfaction'],
                    'confidence_score': final_state['confidence_score'],
                    'recommendations_count': len(final_state['recommendations'])
                }
            )
            
            return self._format_output(final_state)
            
        except Exception as e:
            app_logger.error(f"Error in get_comprehensive_advice: {str(e)}")
            raise AgentExecutionError(f"Failed to generate comprehensive advice: {str(e)}")
    
    def _process_client_data(self, state: AdvisorState) -> AdvisorState:
        """Process and validate client data."""
        try:
            client_data = state['client_data']
            
            # Convert to DataFrame for preprocessing
            df = self.data_loader.create_sample_data(1)  # Template
            df.iloc[0] = client_data  # Replace with actual client data
            
            # Preprocess the data
            X_processed, _ = self.preprocessor.transform(df)
            
            # Store processed data
            state['client_data']['processed_features'] = X_processed[0].tolist()
            state['client_data']['feature_names'] = self.preprocessor.get_feature_names()
            
            # Log reasoning step
            reasoning = f"Processed client data for {client_data.get('client_id', 'unknown')}. "
            reasoning += f"Generated {len(state['client_data']['feature_names'])} features."
            state['reasoning_steps'].append(reasoning)
            
            self.agent_logger.log_reasoning_step(
                state['client_id'],
                len(state['reasoning_steps']),
                reasoning
            )
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in data processing: {str(e)}")
            raise AgentExecutionError(f"Data processing failed: {str(e)}")
    
    def _make_predictions(self, state: AdvisorState) -> AdvisorState:
        """Make predictions for risk tolerance, trust, and satisfaction."""
        try:
            client_data = state['client_data']
            processed_features = client_data['processed_features']
            
            # Make predictions
            predictions = self.prediction_models.predict_all(processed_features)
            
            state['risk_tolerance'] = predictions['risk_tolerance']
            state['trust_in_institutions'] = predictions['trust_in_institutions']
            state['user_satisfaction'] = predictions['user_satisfaction']
            
            # Log predictions
            self.agent_logger.log_prediction(state['client_id'], predictions)
            
            # Add reasoning step
            reasoning = f"Made predictions: Risk Tolerance={state['risk_tolerance']:.2f}, "
            reasoning += f"Trust={state['trust_in_institutions']:.2f}, "
            reasoning += f"Satisfaction={state['user_satisfaction']:.2f}"
            state['reasoning_steps'].append(reasoning)
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in predictions: {str(e)}")
            raise AgentExecutionError(f"Prediction failed: {str(e)}")
    
    def _estimate_uncertainty(self, state: AdvisorState) -> AdvisorState:
        """Estimate uncertainty for all predictions."""
        try:
            client_data = state['client_data']
            processed_features = client_data['processed_features']
            
            # Get uncertainty estimates
            uncertainty = self.prediction_models.estimate_uncertainty(processed_features)
            
            state['uncertainty_estimates'] = uncertainty
            
            # Log uncertainty
            self.agent_logger.log_uncertainty(state['client_id'], uncertainty)
            
            # Add reasoning step
            reasoning = f"Estimated uncertainty: Risk Tolerance ±{uncertainty['risk_tolerance']:.2f}, "
            reasoning += f"Trust ±{uncertainty['trust_in_institutions']:.2f}, "
            reasoning += f"Satisfaction ±{uncertainty['user_satisfaction']:.2f}"
            state['reasoning_steps'].append(reasoning)
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in uncertainty estimation: {str(e)}")
            raise AgentExecutionError(f"Uncertainty estimation failed: {str(e)}")
    
    def _generate_explanations(self, state: AdvisorState) -> AdvisorState:
        """Generate explanations for predictions."""
        try:
            client_data = state['client_data']
            processed_features = client_data['processed_features']
            feature_names = client_data['feature_names']
            
            # Generate SHAP explanations
            shap_explanations = self.shap_explainer.explain_predictions(
                processed_features, feature_names
            )
            
            # Generate LIME explanations
            lime_explanations = self.lime_explainer.explain_predictions(
                processed_features, feature_names
            )
            
            state['explanations'] = {
                'shap': shap_explanations,
                'lime': lime_explanations
            }
            
            # Log explanations
            explanation_text = f"Generated explanations using SHAP and LIME"
            self.agent_logger.log_explanation(state['client_id'], explanation_text)
            
            # Add reasoning step
            reasoning = "Generated explainable insights using SHAP and LIME methods"
            state['reasoning_steps'].append(reasoning)
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in explainability: {str(e)}")
            raise AgentExecutionError(f"Explainability generation failed: {str(e)}")
    
    def _validate_risk_alignment(self, state: AdvisorState) -> AdvisorState:
        """Validate risk alignment and compliance."""
        try:
            client_data = state['client_data']
            risk_tolerance = state['risk_tolerance']
            
            # Perform risk validation
            validation_result = self.risk_validator.validate_client_profile(
                client_data, risk_tolerance
            )
            
            state['risk_validation'] = validation_result
            
            # Log validation
            self.agent_logger.log_validation(state['client_id'], validation_result)
            
            # Add reasoning step
            reasoning = f"Risk validation completed: Alignment score={validation_result['alignment_score']:.2f}"
            if validation_result['warnings']:
                reasoning += f", Warnings: {len(validation_result['warnings'])}"
            state['reasoning_steps'].append(reasoning)
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in risk validation: {str(e)}")
            raise AgentExecutionError(f"Risk validation failed: {str(e)}")
    
    def _perform_iterative_reasoning(self, state: AdvisorState) -> AdvisorState:
        """Perform iterative reasoning for complex decisions."""
        try:
            client_data = state['client_data']
            predictions = {
                'risk_tolerance': state['risk_tolerance'],
                'trust_in_institutions': state['trust_in_institutions'],
                'user_satisfaction': state['user_satisfaction']
            }
            
            # Perform iterative reasoning
            reasoning_result = self.reasoning_engine.reason_about_client(
                client_data, predictions, state['explanations']
            )
            
            # Update reasoning steps
            state['reasoning_steps'].extend(reasoning_result['reasoning_steps'])
            
            # Add reasoning step
            reasoning = f"Completed {len(reasoning_result['reasoning_steps'])} iterative reasoning steps"
            state['reasoning_steps'].append(reasoning)
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in iterative reasoning: {str(e)}")
            raise AgentExecutionError(f"Iterative reasoning failed: {str(e)}")
    
    def _generate_recommendations(self, state: AdvisorState) -> AdvisorState:
        """Generate personalized recommendations."""
        try:
            client_data = state['client_data']
            predictions = {
                'risk_tolerance': state['risk_tolerance'],
                'trust_in_institutions': state['trust_in_institutions'],
                'user_satisfaction': state['user_satisfaction']
            }
            
            # Generate recommendations using LLM
            prompt = self._create_recommendation_prompt(client_data, predictions, state)
            
            response = self.llm.invoke([
                SystemMessage(content="You are a professional financial advisor providing personalized recommendations."),
                HumanMessage(content=prompt)
            ])
            
            # Parse recommendations
            recommendations = self._parse_recommendations(response.content)
            state['recommendations'] = recommendations
            
            # Calculate confidence score
            state['confidence_score'] = self._calculate_confidence_score(state)
            
            # Add reasoning step
            reasoning = f"Generated {len(recommendations)} personalized recommendations"
            state['reasoning_steps'].append(reasoning)
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in recommendation generation: {str(e)}")
            raise AgentExecutionError(f"Recommendation generation failed: {str(e)}")
    
    def _synthesize_results(self, state: AdvisorState) -> AdvisorState:
        """Synthesize all results into final output."""
        try:
            # Add final reasoning step
            reasoning = "Synthesized all components into comprehensive financial advice"
            state['reasoning_steps'].append(reasoning)
            
            return state
            
        except Exception as e:
            app_logger.error(f"Error in final synthesis: {str(e)}")
            raise AgentExecutionError(f"Final synthesis failed: {str(e)}")
    
    def _create_recommendation_prompt(self, client_data: Dict[str, Any], 
                                   predictions: Dict[str, float], 
                                   state: AdvisorState) -> str:
        """Create prompt for recommendation generation."""
        
        prompt = f"""
        Based on the following client profile and predictions, provide personalized financial recommendations:

        CLIENT PROFILE:
        - Age: {client_data.get('age', 'N/A')}
        - Employment Status: {client_data.get('employment_status', 'N/A')}
        - Annual Income: ${client_data.get('annual_income_usd', 0):,.2f}
        - Investment Portfolio: ${client_data.get('investment_portfolio_usd', 0):,.2f}
        - Primary Goal: {client_data.get('primary_goal', 'N/A')}
        - Time Horizon: {client_data.get('time_horizon_years', 'N/A')} years
        - Target Amount: ${client_data.get('target_amount_usd', 0):,.2f}

        PREDICTIONS:
        - Risk Tolerance (1-10): {predictions['risk_tolerance']:.2f}
        - Trust in Institutions (1-10): {predictions['trust_in_institutions']:.2f}
        - Expected User Satisfaction (1-5): {predictions['user_satisfaction']:.2f}

        RISK VALIDATION:
        - Alignment Score: {state['risk_validation'].get('alignment_score', 'N/A')}
        - Warnings: {len(state['risk_validation'].get('warnings', []))}

        UNCERTAINTY ESTIMATES:
        {json.dumps(state['uncertainty_estimates'], indent=2)}

        Please provide 3-5 specific, actionable recommendations that:
        1. Align with the client's risk tolerance
        2. Address their primary financial goal
        3. Consider their time horizon and target amount
        4. Account for uncertainty in predictions
        5. Include specific investment products or strategies

        Format each recommendation as:
        ## Recommendation [X]
        **Strategy**: [Brief description]
        **Rationale**: [Why this recommendation]
        **Risk Level**: [Low/Medium/High]
        **Expected Outcome**: [What this should achieve]
        **Implementation Steps**: [Specific steps to take]

        """
        
        return prompt
    
    def _parse_recommendations(self, response_text: str) -> List[Dict[str, Any]]:
        """Parse recommendations from LLM response."""
        recommendations = []
        
        # Simple parsing - in production, use more sophisticated parsing
        sections = response_text.split('## Recommendation')
        
        for i, section in enumerate(sections[1:], 1):  # Skip first empty section
            rec = {
                'id': i,
                'title': f"Recommendation {i}",
                'content': section.strip(),
                'priority': 'medium'  # Default priority
            }
            recommendations.append(rec)
        
        return recommendations
    
    def _calculate_confidence_score(self, state: AdvisorState) -> float:
        """Calculate overall confidence score."""
        # Base confidence from prediction uncertainty
        uncertainty_scores = list(state['uncertainty_estimates'].values())
        avg_uncertainty = sum(uncertainty_scores) / len(uncertainty_scores)
        
        # Adjust based on risk validation
        alignment_score = state['risk_validation'].get('alignment_score', 0.5)
        
        # Combine factors
        confidence = (1 - avg_uncertainty) * 0.6 + alignment_score * 0.4
        
        return max(0, min(1, confidence))
    
    def _format_output(self, state: AdvisorState) -> Dict[str, Any]:
        """Format the final output."""
        return {
            'client_id': state['client_id'],
            'predictions': {
                'risk_tolerance': state['risk_tolerance'],
                'trust_in_institutions': state['trust_in_institutions'],
                'user_satisfaction': state['user_satisfaction']
            },
            'uncertainty_estimates': state['uncertainty_estimates'],
            'explanations': state['explanations'],
            'risk_validation': state['risk_validation'],
            'recommendations': state['recommendations'],
            'reasoning_chain': state['reasoning_steps'],
            'confidence_score': state['confidence_score'],
            'timestamp': state['timestamp']
        }
    
    async def get_conversation_history(self, client_id: str) -> List[Dict[str, Any]]:
        """Get conversation history for a client."""
        try:
            config = {"configurable": {"thread_id": client_id}}
            checkpoint = self.memory.get(config)
            
            if checkpoint and 'messages' in checkpoint:
                return [
                    {
                        'type': type(msg).__name__,
                        'content': msg.content,
                        'timestamp': getattr(msg, 'timestamp', None)
                    }
                    for msg in checkpoint['messages']
                ]
            
            return []
            
        except Exception as e:
            app_logger.error(f"Error getting conversation history: {str(e)}")
            return []
