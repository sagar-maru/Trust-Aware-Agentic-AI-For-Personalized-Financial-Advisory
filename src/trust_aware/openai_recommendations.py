"""
OpenAI API Integration for Enhanced Recommendations
Generates AI-powered personalized investment recommendations.
"""

import os
import json
import asyncio
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)

class OpenAIRecommendationEngine:
    """AI-powered recommendation engine using OpenAI API"""

    def __init__(self):
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("LLM_MODEL", os.getenv("OPENAI_MODEL", "gpt-5-nano"))
        self.llm_enabled = os.getenv("LLM_ENABLE", "false").lower() == "true"
        self.max_tokens = 1000

    def check_llm_status(self) -> Dict[str, Any]:
        """Check if LLM is enabled and available"""
        return {
            "enabled": self.llm_enabled,
            "available": self.llm_enabled and bool(self.api_key),
            "model": self.model,
            "has_api_key": bool(self.api_key)
        }

    async def generate_enhanced_recommendations(
        self,
        predictions: Dict[str, float],
        client_data: Dict[str, Any],
        market_data: Dict[str, Any],
        trust_analysis: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate AI-enhanced recommendations or fallback if API unavailable"""
        risk_tol = predictions.get('risk_tolerance', 'NOT_FOUND')
        logger.info(f"[OPENAI_REC] generate_enhanced_recommendations called with risk_tolerance: {risk_tol}")
        
        # Check if LLM is enabled
        if not self.llm_enabled:
            logger.info("[LLM DISABLED] Using fallback recommendations")
            return self._generate_fallback_recommendations(predictions, client_data, market_data)

        try:
            if not self.api_key:
                logger.warning("No OpenAI API key - using fallback recommendations")
                return self._generate_fallback_recommendations(predictions, client_data, market_data)

            # Build AI context prompt
            context = self._build_ai_context(predictions, client_data, market_data, trust_analysis)

            # Call OpenAI API
            ai_response = await self._call_openai_api(context)

            # Parse response into structured recommendations
            recommendations = self._parse_ai_response(ai_response, predictions, client_data)

            return {
                "method": f"openai_{self.model}",
                "recommendations": recommendations,
                "ai_confidence": 0.85,
                "source": "ai_generated",
                "llm_enabled": True
            }

        except Exception as e:
            logger.error(f"AI recommendation error: {str(e)}")
            logger.info("Falling back to rule-based recommendations")
            return self._generate_fallback_recommendations(predictions, client_data, market_data)

    def _build_ai_context(
        self,
        predictions: Dict[str, float],
        client_data: Dict[str, Any],
        market_data: Dict[str, Any],
        trust_analysis: Dict[str, Any]
    ) -> str:
        """Build context prompt for AI"""
        
        # Safely extract values with defaults
        age = client_data.get('age', 'N/A')
        income = client_data.get('annual_income_usd', 0)
        debt = client_data.get('total_debt_usd', 0)
        portfolio = client_data.get('investment_portfolio_usd', 0)
        horizon = client_data.get('time_horizon_years', 10)
        goal = client_data.get('primary_goal', 'N/A')
        dependents = client_data.get('dependents_count', 0)
        
        risk_tol = predictions.get('risk_tolerance', 5)
        trust_inst = predictions.get('trust_in_institutions', 5)
        satisfaction = predictions.get('user_satisfaction', 3)
        
        trust_score = trust_analysis.get('trust', {}).get('trust_score', 0.5)
        confidence = trust_analysis.get('confidence', {}).get('statistical_confidence', 0.7)
        calibration_needed = trust_analysis.get('calibration', {}).get('calibration_needed', False)
        
        market_conditions = market_data.get('market_conditions', {})
        sentiment = market_conditions.get('sentiment', 'neutral')
        volatility = market_conditions.get('volatility', 0.15)
        sp500_change = market_conditions.get('sp500_change', 0)
        
        economic = market_data.get('economic_indicators', {})
        interest_rate = economic.get('interest_rate', 0.04)
        inflation = economic.get('inflation_rate', 0.03)
        
        context = f"""CLIENT PROFILE:
- Age: {age}
- Annual Income: ${income:,}
- Total Debt: ${debt:,}
- Investment Portfolio: ${portfolio:,}
- Time Horizon: {horizon} years
- Primary Goal: {goal}
- Dependents: {dependents}

PREDICTIONS:
- Risk Tolerance: {risk_tol:.1f}/10
- Trust in Institutions: {trust_inst:.1f}/10
- User Satisfaction: {satisfaction:.1f}/5

TRUST-CONFIDENCE ANALYSIS:
- Trust Score: {trust_score:.1%}
- Statistical Confidence: {confidence:.1%}
- Calibration Needed: {calibration_needed}

MARKET CONDITIONS:
- Sentiment: {sentiment}
- Volatility: {volatility:.1%}
- S&P 500 Change: {sp500_change:+.2%}
- Interest Rate: {interest_rate:.1%}
- Inflation: {inflation:.1%}

REQUIREMENTS:
Generate 3-5 personalized investment recommendations in JSON format:
[
  {{
    "title": "Recommendation name",
    "category": "Portfolio category: retirement, equities, fixed_income, cash_equivalents, alternative, education, debt_management",
    "asset_classes": ["List of specific assets like: S&P 500 Index Fund, Treasury Bonds, Blue Chip Stocks, etc."],
    "asset_allocation": "Specific allocation percentages",
    "risk_level": "Conservative/Moderate/Aggressive",
    "expected_return": "X-Y% annually",
    "time_horizon": "Short/Medium/Long term",
    "ethical_considerations": "ESG factors",
    "rationale": "2-3 sentence explanation"
  }}
]

CRITICAL: Risk Tolerance is {risk_tol:.1f}/10.
- If Risk Tolerance <= 4.0: Generate ONLY Conservative recommendations (risk_level: "Conservative", expected_return: "3-6% annually")
- If Risk Tolerance 4.1-5.8: Generate ONLY Moderate recommendations (risk_level: "Moderate", expected_return: "5-8% annually")
- If Risk Tolerance > 5.8: Generate Aggressive recommendations (risk_level: "Aggressive", expected_return: "7-12% annually")

All recommendations MUST strictly match the risk tolerance level of {risk_tol:.1f}/10.
Goal: {goal}."""
        return context
    
    async def _call_openai_api(self, context: str) -> str:
        """Call OpenAI API with retry logic"""
        try:
            import openai
            
            client = openai.AsyncOpenAI(api_key=self.api_key)
            
            messages = [
                {
                    "role": "system",
                    "content": "You are an expert financial advisor. Provide JSON-formatted investment recommendations."
                },
                {"role": "user", "content": context}
            ]
            
            params = {
                "model": self.model,
                "messages": messages
            }
            
            # Handle different parameter names and constraints for different models
            if "nano" in self.model.lower() or "gpt-5" in self.model.lower():
                params["max_completion_tokens"] = self.max_tokens
                # gpt-5-nano doesn't support temperature parameter
            else:
                params["max_tokens"] = self.max_tokens
                params["temperature"] = 0.7
            
            response = await client.chat.completions.create(**params)
            
            if not response or not response.choices:
                raise Exception("Empty response from OpenAI")
            
            print("LLM RESPONSE:: ", response.choices[0].message.content)
            
            return response.choices[0].message.content
            
        except ImportError:
            logger.error("OpenAI library not installed")
            raise Exception("OpenAI library not available")
        except Exception as e:
            logger.error(f"OpenAI API call failed: {str(e)}")
            raise
    
    def _parse_ai_response(self, ai_response: str, predictions: Dict[str, float], client_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse AI response into structured recommendations"""
        try:
            # Try to extract JSON from response
            recommendations = []
            
            # Look for JSON array in the response
            try:
                # Find JSON array pattern
                start_idx = ai_response.find('[')
                end_idx = ai_response.rfind(']')
                
                if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                    json_str = ai_response[start_idx:end_idx+1]
                    parsed = json.loads(json_str)
                    if isinstance(parsed, list):
                        recommendations = parsed
            except json.JSONDecodeError:
                logger.warning("Could not parse JSON from AI response, using text parsing")
            
            # If JSON parsing failed, create structured recommendations from text
            if not recommendations:
                recommendations = self._parse_text_response(ai_response, predictions, client_data)
            
            # Ensure proper structure with category and asset_classes
            structured_recs = []
            risk_tol = predictions.get('risk_tolerance', 5)
            logger.info(f"[OPENAI_REC] _parse_ai_response using risk_tolerance: {risk_tol}")
            # Always derive risk_level and expected_return from risk tolerance to ensure consistency
            correct_risk_level = self._get_risk_level(risk_tol)
            correct_expected_return = self._get_expected_return_for_risk(risk_tol)
            logger.info(f"[OPENAI_REC] Derived risk_level: {correct_risk_level}, expected_return: {correct_expected_return}")

            for i, rec in enumerate(recommendations[:5], 1):
                structured_rec = {
                    "id": f"rec_{i}",
                    "title": rec.get("title", f"Investment Strategy {i}"),
                    "category": rec.get("category", self._infer_category(rec.get("title", ""))),
                    "asset_classes": rec.get("asset_classes", self._extract_asset_classes(rec.get("asset_allocation", ""))),
                    "description": rec.get("description", ""),
                    "asset_allocation": rec.get("asset_allocation", "60% stocks, 40% bonds"),
                    "risk_level": correct_risk_level,  # Always use derived value, ignore AI's potentially wrong value
                    "expected_return": correct_expected_return,  # Always use derived value
                    "time_horizon": rec.get("time_horizon", f"{client_data.get('time_horizon_years', 10)} years"),
                    "ethical_considerations": rec.get("ethical_considerations", "Diversified portfolio"),
                    "rationale": rec.get("rationale", rec.get("description", "Balanced investment approach")),
                    "confidence": 0.85
                }
                structured_recs.append(structured_rec)
            
            return structured_recs
            
        except Exception as e:
            logger.error(f"Error parsing AI response: {str(e)}")
            return self._create_basic_recommendations(predictions, client_data)
    
    def _parse_text_response(self, text: str, predictions: Dict[str, float], client_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Parse text response when JSON is not available"""
        recommendations = []
        lines = text.strip().split('\n')
        
        current_rec = {}
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            # Look for numbered recommendations
            if line[0].isdigit() and '.' in line[:3]:
                if current_rec:
                    recommendations.append(current_rec)
                current_rec = {"title": line[line.find('.')+1:].strip(), "description": ""}
            elif ':' in line and current_rec:
                key, value = line.split(':', 1)
                key = key.strip().lower().replace(' ', '_')
                current_rec[key] = value.strip()
            elif current_rec:
                current_rec["description"] += line + " "
        
        if current_rec:
            recommendations.append(current_rec)
        
        return recommendations if recommendations else self._create_basic_recommendations(predictions, client_data)
    
    def _get_risk_level(self, risk_tolerance: float) -> str:
        """Determine risk level from risk tolerance score - aligned with prediction_engine.py"""
        if risk_tolerance <= 4:
            return "Conservative"
        elif risk_tolerance <= 5.8:
            return "Moderate"
        else:
            return "Aggressive"

    def _get_expected_return_for_risk(self, risk_tolerance: float) -> str:
        """Determine expected return range based on risk tolerance score - aligned with prompt thresholds"""
        if risk_tolerance <= 4:
            return "3-6% annually"
        elif risk_tolerance <= 5.8:
            return "5-8% annually"
        else:
            return "7-12% annually"
    
    def _infer_category(self, title: str) -> str:
        """Infer category from recommendation title"""
        title_lower = title.lower()
        if any(word in title_lower for word in ['retirement', 'ira', '401k', 'pension']):
            return 'retirement'
        elif any(word in title_lower for word in ['bond', 'treasury', 'fixed income']):
            return 'fixed_income'
        elif any(word in title_lower for word in ['cash', 'savings', 'cd', 'money market']):
            return 'cash_equivalents'
        elif any(word in title_lower for word in ['crypto', 'alternative', 'commodity']):
            return 'alternative'
        elif any(word in title_lower for word in ['529', 'education']):
            return 'education'
        elif any(word in title_lower for word in ['debt', 'loan']):
            return 'debt_management'
        else:
            return 'equities'

    def _extract_asset_classes(self, allocation: str) -> List[str]:
        """Extract asset classes from allocation string"""
        if not allocation:
            return []
        # Common asset class keywords
        asset_keywords = {
            'stocks': 'Stocks',
            'equities': 'Stocks',
            'bonds': 'Bonds',
            'treasury': 'Treasury Bonds',
            'dividend': 'Dividend Stocks',
            'blue chip': 'Blue Chip Stocks',
            'blue-chip': 'Blue Chip Stocks',
            'growth': 'Growth Stocks',
            'index': 'Index Funds',
            'etf': 'ETFs',
            'international': 'International Funds',
            'reit': 'REITs',
            'cash': 'Cash',
            'alternative': 'Alternatives',
            'crypto': 'Crypto Assets',
            'sector': 'Sector ETFs'
        }
        found = []
        alloc_lower = allocation.lower()
        for keyword, label in asset_keywords.items():
            if keyword in alloc_lower and label not in found:
                found.append(label)
        return found if found else ['Diversified Mix']

    def _create_basic_recommendations(self, predictions: Dict[str, float], client_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Create basic recommendations based on risk tolerance - aligned with prediction_engine.py"""
        risk_tol = predictions.get('risk_tolerance', 5)
        horizon = client_data.get('time_horizon_years', 10)

        if risk_tol <= 4:
            return [
                {
                    "title": "Conservative Income Portfolio",
                    "category": "fixed_income",
                    "asset_classes": ["Treasury Bonds", "High-Grade Corporate Bonds", "Dividend Stocks", "Cash"],
                    "asset_allocation": "70% bonds, 20% dividend stocks, 10% cash",
                    "risk_level": "Conservative",
                    "expected_return": "3-5% annually",
                    "rationale": "Focus on capital preservation and steady income",
                    "ethical_considerations": "High-quality bonds and dividend aristocrats"
                },
                {
                    "title": "Balanced Conservative Strategy",
                    "category": "equities",
                    "asset_classes": ["Corporate Bonds", "Blue Chip Stocks", "REITs"],
                    "asset_allocation": "50% bonds, 40% blue-chip stocks, 10% REITs",
                    "risk_level": "Conservative to Moderate",
                    "expected_return": "4-6% annually",
                    "rationale": "Conservative growth with some equity exposure"
                }
            ]
        elif risk_tol <= 5.8:
            return [
                {
                    "title": "Balanced Growth Portfolio",
                    "category": "equities",
                    "asset_classes": ["Index Funds", "Corporate Bonds", "Alternatives"],
                    "asset_allocation": "60% diversified stocks, 30% bonds, 10% alternatives",
                    "risk_level": "Moderate",
                    "expected_return": "6-8% annually",
                    "rationale": "Balanced approach for long-term growth"
                },
                {
                    "title": "Strategic Asset Allocation",
                    "category": "equities",
                    "asset_classes": ["Stocks", "Bonds", "International Funds"],
                    "asset_allocation": "55% stocks, 35% bonds, 10% international",
                    "risk_level": "Moderate",
                    "expected_return": "5-7% annually",
                    "rationale": "Diversified strategy with international exposure"
                }
            ]
        else:
            return [
                {
                    "title": "Aggressive Growth Strategy",
                    "category": "equities",
                    "asset_classes": ["Growth Stocks", "Alternatives", "Cash"],
                    "asset_allocation": "80% growth stocks, 15% alternatives, 5% cash",
                    "risk_level": "Aggressive",
                    "expected_return": "8-12% annually",
                    "rationale": "Maximum growth potential with higher risk tolerance"
                },
                {
                    "title": "Dynamic Growth Portfolio",
                    "category": "equities",
                    "asset_classes": ["Stocks", "Sector ETFs", "Emerging Markets"],
                    "asset_allocation": "70% stocks, 20% sector ETFs, 10% emerging markets",
                    "risk_level": "Aggressive",
                    "expected_return": "9-15% annually",
                    "rationale": "Aggressive growth with sector concentration"
                }
            ]
    
    def _generate_fallback_recommendations(
        self, 
        predictions: Dict[str, float], 
        client_data: Dict[str, Any], 
        market_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate fallback recommendations when AI is unavailable"""
        
        recommendations = self._create_basic_recommendations(predictions, client_data)
        
        # Add market adjustment notes
        market_sentiment = market_data.get('market_conditions', {}).get('sentiment', 'neutral')
        for rec in recommendations:
            if market_sentiment == "bearish":
                rec["market_note"] = "Consider reducing equity exposure due to bearish market conditions"
            elif market_sentiment == "bullish":
                rec["market_note"] = "Opportunity for increased equity exposure in bullish market"
            else:
                rec["market_note"] = "Maintain current allocation in neutral market conditions"
        
        # Add IDs and confidence
        final_recs = []
        for i, rec in enumerate(recommendations[:3], 1):
            final_recs.append({
                "id": f"rec_{i}",
                **rec,
                "time_horizon": f"{client_data.get('time_horizon_years', 10)} years",
                "confidence": 0.75,
                "source": "algorithmic_fallback"
            })
        
        return {
            "method": "fallback_algorithmic",
            "recommendations": final_recs,
            "ai_confidence": 0.75,
            "source": "fallback",
            "fallback_reason": "OpenAI API unavailable or error occurred"
        }


# Initialize engine
recommendation_engine = OpenAIRecommendationEngine()

async def get_ai_enhanced_recommendations(
    predictions: Dict[str, float],
    client_data: Dict[str, Any],
    market_data: Dict[str, Any],
    trust_analysis: Dict[str, Any]
) -> Dict[str, Any]:
    """Main entry point for AI-enhanced recommendations"""
    return await recommendation_engine.generate_enhanced_recommendations(
        predictions, client_data, market_data, trust_analysis
    )


if __name__ == "__main__":
    # Demo
    async def demo():
        predictions = {"risk_tolerance": 5.2, "trust_in_institutions": 5.3, "user_satisfaction": 3.1}
        client_data = {
            "age": 35,
            "annual_income_usd": 85000,
            "total_debt_usd": 25000,
            "investment_portfolio_usd": 50000,
            "time_horizon_years": 25,
            "primary_goal": "Retirement",
            "dependents_count": 2
        }
        market_data = {
            "market_conditions": {"sentiment": "neutral", "volatility": 0.18, "sp500_change": 0.02},
            "economic_indicators": {"interest_rate": 0.042, "inflation_rate": 0.032}
        }
        trust_analysis = {
            "trust": {"trust_score": 0.65},
            "confidence": {"statistical_confidence": 0.87},
            "calibration": {"calibration_needed": False}
        }
        
        result = await get_ai_enhanced_recommendations(predictions, client_data, market_data, trust_analysis)
        print(f"Method: {result['method']}")
        print(f"Recommendations: {len(result['recommendations'])}")
        for rec in result['recommendations']:
            print(f"  - {rec['title']}: {rec['asset_allocation']}")
    
    asyncio.run(demo())