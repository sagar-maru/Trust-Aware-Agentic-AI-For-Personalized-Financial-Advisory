"""
Real-Time Market Data Integration
Provides current market conditions for enhanced predictions.
"""

import asyncio
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any, Optional
import logging
import importlib.util

logger = logging.getLogger(__name__)

class RealTimeMarketData:
    """Real-time market data provider with simulation for demo purposes"""
    
    def __init__(self):
        self.last_update = None
        self.cache_duration = timedelta(minutes=15)  # Update every 15 minutes
        self.cached_data = None
        
    async def get_current_market_data(self) -> Dict[str, Any]:
        """Get current market data (real-time or simulated)"""
        try:
            # Check if we need to refresh data
            if (self.cached_data is None or 
                self.last_update is None or 
                datetime.now() - self.last_update > self.cache_duration):
                
                await self._refresh_market_data()
            
            return self.cached_data
            
        except Exception as e:
            logger.error(f"Error getting market data: {str(e)}")
            return self._get_fallback_data()
    
    async def _refresh_market_data(self):
        """Refresh market data from external APIs"""
        try:
            # Simulate API calls with realistic market data
            await asyncio.sleep(0.1)  # Simulate network latency
            
            # Generate realistic market conditions
            current_volatility = np.random.normal(0.18, 0.02)  # ~18% volatility
            current_volatility = max(0.05, min(0.40, current_volatility))  # Clamp to reasonable range
            
            # Market sentiment based on volatility and other factors
            if current_volatility < 0.12:
                market_sentiment = "bullish"
            elif current_volatility < 0.25:
                market_sentiment = "neutral"
            else:
                market_sentiment = "bearish"
            
            # S&P 500 performance (daily change)
            sp500_change = np.random.normal(0.001, 0.015)  # ~0.1% daily change with 1.5% std
            sp500_change = max(-0.05, min(0.05, sp500_change))  # Clamp to ±5%
            
            # Bond yields (realistic range)
            bond_yield = np.random.normal(0.042, 0.005)  # ~4.2% with 0.5% std
            bond_yield = max(0.01, min(0.08, bond_yield))  # Clamp to 1-8%
            
            # Economic indicators
            inflation_rate = np.random.normal(0.032, 0.003)  # ~3.2% inflation
            inflation_rate = max(0.01, min(0.08, inflation_rate))
            
            gdp_growth = np.random.normal(0.024, 0.005)  # ~2.4% GDP growth
            gdp_growth = max(-0.02, min(0.06, gdp_growth))
            
            unemployment_rate = np.random.normal(0.037, 0.002)  # ~3.7% unemployment
            unemployment_rate = max(0.02, min(0.10, unemployment_rate))
            
            interest_rate = np.random.normal(0.053, 0.002)  # ~5.3% interest rate
            interest_rate = max(0.01, min(0.08, interest_rate))
            
            # Sector performance
            sector_performance = {
                "technology": np.random.normal(0.002, 0.02),
                "healthcare": np.random.normal(0.001, 0.015),
                "finance": np.random.normal(0.0005, 0.018),
                "energy": np.random.normal(0.0015, 0.025),
                "consumer_goods": np.random.normal(0.0008, 0.012)
            }
            
            # Cache the data
            self.cached_data = {
                "timestamp": datetime.now().isoformat(),
                "market_conditions": {
                    "volatility": current_volatility,
                    "sentiment": market_sentiment,
                    "sp500_change": sp500_change,
                    "bond_yield": bond_yield
                },
                "economic_indicators": {
                    "inflation_rate": inflation_rate,
                    "gdp_growth": gdp_growth,
                    "unemployment_rate": unemployment_rate,
                    "interest_rate": interest_rate
                },
                "sector_performance": sector_performance,
                "data_source": "simulated_real_time",
                "update_frequency": "15_minutes"
            }
            
            self.last_update = datetime.now()
            logger.info(f"Market data refreshed: volatility={current_volatility:.3f}, sentiment={market_sentiment}")
            
        except Exception as e:
            logger.error(f"Error refreshing market data: {str(e)}")
            self.cached_data = self._get_fallback_data()
    
    def _get_fallback_data(self) -> Dict[str, Any]:
        """Get fallback market data when real data is unavailable"""
        return {
            "timestamp": datetime.now().isoformat(),
            "market_conditions": {
                "volatility": 0.18,
                "sentiment": "neutral",
                "sp500_change": 0.001,
                "bond_yield": 0.042
            },
            "economic_indicators": {
                "inflation_rate": 0.032,
                "gdp_growth": 0.024,
                "unemployment_rate": 0.037,
                "interest_rate": 0.053
            },
            "sector_performance": {
                "technology": 0.002,
                "healthcare": 0.001,
                "finance": 0.0005,
                "energy": 0.0015,
                "consumer_goods": 0.0008
            },
            "data_source": "fallback",
            "update_frequency": "static"
        }
    
    def assess_market_risk(self, market_data: Dict[str, Any]) -> Dict[str, Any]:
        """Assess current market risk level"""
        try:
            volatility = market_data["market_conditions"]["volatility"]
            sentiment = market_data["market_conditions"]["sentiment"]
            sp500_change = market_data["market_conditions"]["sp500_change"]
            
            # Calculate risk score (0-1, higher = more risk)
            volatility_risk = min(volatility / 0.3, 1.0)  # Normalize to 0-1
            sentiment_risk = 0.0 if sentiment == "bullish" else (0.5 if sentiment == "neutral" else 1.0)
            trend_risk = max(0, -sp500_change / 0.05)  # Negative trend increases risk
            
            overall_risk = (volatility_risk * 0.5 + sentiment_risk * 0.3 + trend_risk * 0.2)
            
            # Determine risk level
            if overall_risk < 0.3:
                risk_level = "low"
            elif overall_risk < 0.6:
                risk_level = "moderate"
            else:
                risk_level = "high"
            
            return {
                "risk_score": overall_risk,
                "risk_level": risk_level,
                "factors": {
                    "volatility_risk": volatility_risk,
                    "sentiment_risk": sentiment_risk,
                    "trend_risk": trend_risk
                },
                "recommendations": self._get_market_recommendations(risk_level, sentiment)
            }
            
        except Exception as e:
            logger.error(f"Error assessing market risk: {str(e)}")
            return {
                "risk_score": 0.5,
                "risk_level": "moderate",
                "error": str(e)
            }
    
    def _get_market_recommendations(self, risk_level: str, sentiment: str) -> list[str]:
        """Get market-based investment recommendations"""
        recommendations = []
        
        if risk_level == "high":
            recommendations.extend([
                "Consider defensive positions",
                "Increase cash allocation",
                "Focus on quality dividend stocks",
                "Reduce exposure to high volatility sectors"
            ])
        elif risk_level == "moderate":
            recommendations.extend([
                "Maintain balanced portfolio",
                "Consider dollar-cost averaging",
                "Diversify across sectors",
                "Monitor market conditions closely"
            ])
        else:  # low risk
            recommendations.extend([
                "Consider growth opportunities",
                "Gradually increase equity exposure",
                "Look for undervalued sectors",
                "Maintain strategic asset allocation"
            ])
        
        # Sentiment-based adjustments
        if sentiment == "bearish":
            recommendations.append("Maintain defensive posture until sentiment improves")
        elif sentiment == "bullish":
            recommendations.append("Consider opportunistic investments in strong sectors")
        
        return recommendations[:5]  # Limit to top 5 recommendations

# Initialize market data provider
market_data_provider = RealTimeMarketData()

async def get_enhanced_market_data() -> Dict[str, Any]:
    """Get market data with risk assessment"""
    try:
        market_data = await market_data_provider.get_current_market_data()
        risk_assessment = market_data_provider.assess_market_risk(market_data)
        
        return {
            "market_data": market_data,
            "risk_assessment": risk_assessment,
            "enhancement_timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error getting enhanced market data: {str(e)}")
        return {
            "market_data": market_data_provider._get_fallback_data(),
            "risk_assessment": {"risk_score": 0.5, "risk_level": "moderate"},
            "error": str(e)
        }

if __name__ == "__main__":
    async def demo_market_data():
        """Demo the market data functionality"""
        print("Real-Time Market Data Demo")
        print("=" * 40)
        
        enhanced_data = await get_enhanced_market_data()
        
        market_data = enhanced_data["market_data"]
        risk_assessment = enhanced_data["risk_assessment"]
        
        print(f"Market Sentiment: {market_data['market_conditions']['sentiment']}")
        print(f"Volatility: {market_data['market_conditions']['volatility']:.1%}")
        print(f"S&P 500 Change: {market_data['market_conditions']['sp500_change']:+.2%}")
        print(f"Risk Level: {risk_assessment['risk_level']}")
        print(f"Risk Score: {risk_assessment['risk_score']:.2f}")
        
        print("\nRecommendations:")
        for i, rec in enumerate(risk_assessment.get("recommendations", []), 1):
            print(f"  {i}. {rec}")
    
    # Run demo
    asyncio.run(demo_market_data())
