// Standalone function to generate quick answers for common financial questions
// Used when LLM is disabled
function generateQuickAnswer(message, formData, adjustedPredictions, recommendations) {
    const lowerMsg = message.toLowerCase();
    const riskTolerance = adjustedPredictions?.risk_tolerance || formData?.self_rated_risk || 5;
    const timeHorizon = formData?.time_horizon_years || 10;
    const investmentAmount = formData?.investment_portfolio_usd || 0;
    const expectedReturn = riskTolerance <= 4 ? 0.04 : riskTolerance <= 5.8 ? 0.065 : 0.095;
    
    // Helper to convert markdown to HTML
    const fmt = (text) => text
        .replace(/\*\*(.+?)\*\*/g, '<b>$1</b>')  // **text** -> <b>text</b>
        .replace(/\n/g, '<br>');                   // newlines -> <br>
            
    // Question 1: Inflation Impact (check BEFORE 'time horizon' to avoid conflicts)
    if (lowerMsg.includes('inflation')) {
        const inflationRate = 0.03; // 3% average inflation
        const realReturn = expectedReturn - inflationRate;
        const nominalValue = investmentAmount * Math.pow(1 + expectedReturn, timeHorizon);
        const realValue = investmentAmount * Math.pow(1 + realReturn, timeHorizon);
        const purchasingPowerLost = nominalValue - realValue;
        return fmt(`📊 **Inflation Impact Analysis**

**Your Investment Growth (Nominal vs Real):**
• Nominal Value (before inflation): $${nominalValue.toLocaleString('en-US', {maximumFractionDigits: 0})}
• Real Value (after 3% annual inflation): $${realValue.toLocaleString('en-US', {maximumFractionDigits: 0})}
• Purchasing Power Eroded: $${purchasingPowerLost.toLocaleString('en-US', {maximumFractionDigits: 0})}

**Key Insights:**
• Nominal Return: ${(expectedReturn * 100).toFixed(1)}% annually
• Real Return (after inflation): ${(realReturn * 100).toFixed(1)}% annually
• Inflation erodes ~${(inflationRate * 100).toFixed(0)}% of purchasing power each year

💡 **Protection Strategies:**
• ${riskTolerance > 5 ? 'Growth stocks and real estate tend to outpace inflation over long periods.' : 'TIPS (Treasury Inflation-Protected Securities) and I-Bonds provide direct inflation protection.'}
• Diversify across asset classes that historically beat inflation
• Review and adjust your goal amount periodically for inflation`);
    }

    // Question 2: Rebalancing Frequency (check BEFORE 'allocation' to avoid conflicts)
    if (lowerMsg.includes('rebalance') || lowerMsg.includes('rebalancing')) {
        const volatility = riskTolerance > 6 ? 'high' : riskTolerance > 4 ? 'moderate' : 'low';
        const threshold = riskTolerance > 6 ? '5-10%' : riskTolerance > 4 ? '10-15%' : '15-20%';
        return fmt(`⚖️ **Portfolio Rebalancing Strategy**

**Recommended Approach for Your ${riskTolerance <= 4 ? 'Conservative' : riskTolerance <= 5.8 ? 'Balanced' : 'Aggressive'} Profile:**

🗓️ **Time-Based Rebalancing:**
• Frequency: ${riskTolerance > 6 ? 'Quarterly' : 'Annually'}
• Best for: Disciplined investors who prefer routine
• Pros: Simple, reduces emotional decisions
• Cons: May rebalance unnecessarily in stable markets

📊 **Threshold-Based Rebalancing:**
• Trigger: When any asset class deviates ${threshold} from target
• Best for: ${riskTolerance > 6 ? 'Active investors monitoring closely' : 'Hands-off investors'}
• Pros: More tax-efficient, responds to market moves
• Cons: Requires monitoring, may miss optimal timing

💡 **My Recommendation:** Use ${riskTolerance > 6 ? 'threshold-based (5% deviation)' : 'annual rebalancing'} for your ${volatility} volatility portfolio.

**Tax Considerations:** Rebalance in tax-advantaged accounts first to minimize capital gains.`);
    }

    // Question 3: Expected returns with compound calculation
    if (lowerMsg.includes('investment value') || lowerMsg.includes('expected return') || (lowerMsg.includes('time horizon') && !lowerMsg.includes('inflation'))) {
        const futureValue = investmentAmount * Math.pow(1 + expectedReturn, timeHorizon);
        const totalReturn = futureValue - investmentAmount;
        const returnRate = (expectedReturn * 100).toFixed(1);
        return fmt(`Based on your ${formData?.primary_goal} goal with a ${timeHorizon}-year horizon:

💰 **Projected Investment Value: $${futureValue.toLocaleString('en-US', {maximumFractionDigits: 0})}**

📊 Calculation Details:
• Initial Investment: $${investmentAmount.toLocaleString()}
• Expected Annual Return: ~${returnRate}% (based on your risk tolerance of ${riskTolerance.toFixed(1)})
• Time Horizon: ${timeHorizon} years
• Formula: $${investmentAmount.toLocaleString()} × (1 + ${expectedReturn})^${timeHorizon}

📈 Total Expected Gain: $${totalReturn.toLocaleString('en-US', {maximumFractionDigits: 0})}

Note: This is a projection based on historical averages. Actual returns may vary based on market conditions and asset allocation.`);
    }
            
    // Question 4: Asset allocation/diversification
    if (lowerMsg.includes('diversify') || lowerMsg.includes('asset class') || (lowerMsg.includes('allocation') && !lowerMsg.includes('rebalance'))) {
        const recs = recommendations || [];
        const primaryRec = recs[0];
        const secondaryRec = recs[1];
        let response = fmt(`🎯 **Recommended Asset Allocation for Your ${riskTolerance <= 4 ? 'Conservative' : riskTolerance <= 5.8 ? 'Balanced' : 'Aggressive'} Profile**

`);
        if (primaryRec) {
            response += fmt(`**Primary Strategy: ${primaryRec.title}**
• Assets: ${primaryRec.assets?.join(', ') || 'Custom selection'}
• Expected Return: ${primaryRec.expected_return || 'Market average'}
• Risk Level: ${primaryRec.risk_level}

`);
        }
        if (secondaryRec) {
            response += fmt(`**Secondary Strategy: ${secondaryRec.title}**
• Assets: ${secondaryRec.assets?.join(', ') || 'Diversified mix'}
• Expected Return: ${secondaryRec.expected_return || 'Market average'}
• Risk Level: ${secondaryRec.risk_level}

`);
        }
        response += fmt(`💡 **Allocation Principle:** ${riskTolerance <= 4 ? 'Prioritize capital preservation with 60-80% in fixed income and 20-40% in equities.' : riskTolerance <= 5.8 ? 'Balanced growth with 40-60% equities and 40-60% fixed income for steady returns.' : 'Maximize growth with 70-90% equities and higher allocation to alternative assets.'}`);
        return response;
    }
            
    // Question 5: Lump sum vs DCA
    if (lowerMsg.includes('dollar-cost averaging') || lowerMsg.includes('entire amount') || lowerMsg.includes('at once') || lowerMsg.includes('phased')) {
        const volatility = riskTolerance > 6 ? 'high' : riskTolerance > 4 ? 'moderate' : 'low';
        const confidence = adjustedPredictions?.confidence || 'medium';
        return fmt(`📊 **Lump Sum vs Dollar-Cost Averaging Analysis**

**For your profile (Risk: ${riskTolerance.toFixed(1)}, Confidence: ${confidence}):**

✅ **Recommendation: ${riskTolerance <= 5 ? 'Phased Entry (DCA)' : 'Lump Sum Investment'}**

**Rationale:**
• Your risk tolerance suggests ${volatility} volatility comfort
• ${riskTolerance <= 5 ? 'DCA reduces timing risk and smoothens market entry over 3-6 months.' : 'Research shows lump sum outperforms DCA ~67% of the time over long horizons.'}
• With a ${timeHorizon}-year horizon, ${riskTolerance <= 5 ? 'gradual deployment protects against short-term corrections.' : 'time in market matters more than timing the market.'}

**${riskTolerance <= 5 ? 'Suggested DCA Plan:' : 'Suggested Lump Sum Strategy:'}**
${riskTolerance <= 5 ? `Invest $${Math.round(investmentAmount/4).toLocaleString()} monthly for 4 months` : `Deploy full $${investmentAmount.toLocaleString()} immediately into diversified allocation`}

Would you like me to calculate a specific phased entry schedule?`);
    }
            
    // Question 6: Debt vs Investment
    if (lowerMsg.includes('pay off debt') || lowerMsg.includes('invest') || lowerMsg.includes('debt first')) {
        const debt = formData?.total_debt_usd || 0;
        const income = formData?.annual_income_usd || 1;
        const debtRatio = debt / income;
        const highInterestDebt = debt > 0 && formData?.credit_score < 700;
        const debtAdvice = debtRatio > 0.5 || highInterestDebt 
            ? `Your debt-to-income ratio of ${(debtRatio * 100).toFixed(0)}% suggests focusing on debt reduction first. High-interest debt (credit cards, personal loans) typically costs 15-25% annually, which exceeds expected investment returns.<br><br>Suggested approach: Use 70-80% of surplus for debt repayment, 20-30% for investment.`
            : `With manageable debt levels, you can pursue both goals simultaneously. Expected investment returns (${(expectedReturn * 100).toFixed(1)}%) likely exceed your debt interest costs.<br><br>Suggested approach: 50% debt repayment, 50% investment while maintaining emergency fund.`;
        return fmt(`⚖️ **Debt vs Investment Priority Analysis**

**Your Current Position:**
• Total Debt: $${debt.toLocaleString()} (${(debtRatio * 100).toFixed(0)}% of annual income)
• Available to Invest: $${investmentAmount.toLocaleString()}
• Credit Score: ${formData?.credit_score || 'Unknown'} (${highInterestDebt ? 'Higher interest rates likely' : 'Favorable rates'})

✅ **Recommendation: ${debtRatio > 0.5 || highInterestDebt ? 'Prioritize Debt Repayment' : 'Balance Both Strategies'}**

${debtAdvice}

💡 Remember: Clearing high-interest debt provides a "guaranteed return" equal to the interest rate saved.`);
    }
            
    // Question 7: Milestones
    if (lowerMsg.includes('milestone') || lowerMsg.includes('track') || lowerMsg.includes('on track')) {
        const quarterMark = Math.round(timeHorizon * 0.25);
        const halfMark = Math.round(timeHorizon * 0.5);
        const threeQuarterMark = Math.round(timeHorizon * 0.75);
        const quarterValue = investmentAmount * Math.pow(1 + expectedReturn, quarterMark);
        const halfValue = investmentAmount * Math.pow(1 + expectedReturn, halfMark);
        const threeQuarterValue = investmentAmount * Math.pow(1 + expectedReturn, threeQuarterMark);
        const finalValue = investmentAmount * Math.pow(1 + expectedReturn, timeHorizon);
        return fmt(`🎯 **Financial Goal Milestone Tracker**

**Target Values at Key Checkpoints:**

📍 **Year ${quarterMark} (25% of horizon):** $${quarterValue.toLocaleString('en-US', {maximumFractionDigits: 0})}
📍 **Year ${halfMark} (50% of horizon):** $${halfValue.toLocaleString('en-US', {maximumFractionDigits: 0})}
📍 **Year ${threeQuarterMark} (75% of horizon):** $${threeQuarterValue.toLocaleString('en-US', {maximumFractionDigits: 0})}
🏁 **Year ${timeHorizon} (Final Goal):** $${finalValue.toLocaleString('en-US', {maximumFractionDigits: 0})}

**Warning Signals to Watch:**
• Value is 15%+ below milestone target → Increase contributions or adjust allocation
• Value is 20%+ above target → Consider reducing risk to lock in gains
• Major life changes → Reassess timeline and goal amount

💡 **Review Schedule:** Check progress annually or after significant market events.`);
    }
            
    // Question 8: Market Drop Scenario
    if (lowerMsg.includes('market drops') || lowerMsg.includes('drops 20%') || lowerMsg.includes('market crash') || lowerMsg.includes('portfolio drops')) {
        const dropPercent = 20;
        const portfolioValue = investmentAmount * Math.pow(1 + expectedReturn, 1); // After year 1
        const afterDropValue = portfolioValue * (1 - dropPercent / 100);
        const lossAmount = portfolioValue - afterDropValue;
        const recoveryTime = Math.ceil(Math.log(portfolioValue / afterDropValue) / Math.log(1 + expectedReturn));
        const remainingHorizon = timeHorizon - 1;
        const recoveryAdvice = remainingHorizon > recoveryTime 
            ? '✅ Your long horizon allows full recovery with time to spare.'
            : '⚠️ A short horizon may not allow full recovery - consider reducing risk.';
        return fmt(`📉 **Market Drop Scenario Analysis (-${dropPercent}%)**

**Your Portfolio After Year 1:**
• Value before drop: $${portfolioValue.toLocaleString('en-US', {maximumFractionDigits: 0})}
• Value after ${dropPercent}% drop: $${afterDropValue.toLocaleString('en-US', {maximumFractionDigits: 0})}
• Paper Loss: $${lossAmount.toLocaleString('en-US', {maximumFractionDigits: 0})}

**Recovery Projection:**
• Expected recovery time: ~${recoveryTime} years at ${(expectedReturn * 100).toFixed(1)}% annual return
• Remaining time horizon: ${remainingHorizon} years
• ${recoveryAdvice}

**How to Respond:**
• ${riskTolerance <= 4 ? 'This validates your conservative approach. Stay the course.' : riskTolerance <= 5.8 ? 'Stay invested. Historically, markets recover within 2-3 years.' : 'For aggressive investors, drops are buying opportunities. Consider adding more at lower prices.'}
• Avoid panic selling - it locks in losses
• Continue dollar-cost averaging if in accumulation phase

📊 Historical context: S&P 500 has recovered from every 20%+ decline in history.`);
    }
            
    // Default handlers for original questions
    if (lowerMsg.includes('risk') && (lowerMsg.includes('why') || lowerMsg.includes('level'))) {
        return adjustedPredictions?.risk_explanation || fmt(`Your risk tolerance of ${riskTolerance.toFixed(1)} reflects your ${timeHorizon}-year investment horizon, ${formData?.annual_income_usd >= 100000 ? 'higher' : 'moderate'} income level, and stated preference for ${formData?.self_rated_risk <= 3 ? 'conservative' : formData?.self_rated_risk <= 7 ? 'balanced' : 'aggressive'} investments.`);
    }
            
    if (lowerMsg.includes('improve') || lowerMsg.includes('portfolio') || lowerMsg.includes('tips')) {
        return fmt(`Based on your profile, consider: ${formData?.total_debt_usd > formData?.annual_income_usd * 0.5 ? '1) Reducing high-interest debt first. ' : ''}${investmentAmount < 50000 ? '2) Building an emergency fund (3-6 months expenses). ' : ''}${timeHorizon > 20 ? '3) Maximizing tax-advantaged accounts like 401(k) and IRA.' : '3) Focusing on conservative growth funds aligned with your time horizon.'}`);
    }
            
    if (lowerMsg.includes('uncertainty') || lowerMsg.includes('confidence')) {
        return adjustedPredictions?.confidence_explanation || fmt(`The uncertainty in predictions reflects ${formData?.employment_status === 'Self-Employed' ? 'income variability' : 'market unpredictability'} and limited historical data. As you provide more information through dialogue or update your profile, confidence will improve.`);
    }
            
    // No matching quick question found - return null to trigger LLM fallback
    return null;
}
