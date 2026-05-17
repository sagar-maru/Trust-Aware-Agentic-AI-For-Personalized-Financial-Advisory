"""
Trust-Aware Financial Advisor - Modern Web UI
Professional, modern interface for the enhanced API
"""

from flask import Flask, render_template, request, jsonify, send_from_directory
import requests
import json
import os
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = Flask(__name__)

# Configuration
API_BASE_URL = "http://localhost:8004"
app.config['SECRET_KEY'] = 'trust-aware-financial-advisor-2024'

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')

@app.route('/api/health')
def api_health():
    """Check API health status"""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return jsonify(response.json()), response.status_code
    except Exception as e:
        logger.error(f"API health check failed: {str(e)}")
        return jsonify({"status": "unhealthy", "error": str(e)}), 500

@app.route('/api/info')
def api_info():
    """Get API information"""
    try:
        response = requests.get(f"{API_BASE_URL}/", timeout=5)
        return jsonify(response.json()), response.status_code
    except Exception as e:
        logger.error(f"API info failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/models')
def api_models():
    """Get model information"""
    try:
        response = requests.get(f"{API_BASE_URL}/models", timeout=5)
        return jsonify(response.json()), response.status_code
    except Exception as e:
        logger.error(f"API models failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Enhanced prediction endpoint"""
    try:
        # Get form data
        client_data = {
            "client_id": f"WEB_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "age": int(request.form.get('age')),
            "employment_status": request.form.get('employment_status'),
            "annual_income_usd": float(request.form.get('annual_income_usd')),
            "marital_status": request.form.get('marital_status'),
            "dependents_count": int(request.form.get('dependents_count')),
            "credit_score": int(request.form.get('credit_score')),
            "total_debt_usd": float(request.form.get('total_debt_usd')),
            "monthly_expenses_usd": float(request.form.get('monthly_expenses_usd')),
            "emergency_fund_months": int(request.form.get('emergency_fund_months')),
            "investment_portfolio_usd": float(request.form.get('investment_portfolio_usd')),
            "primary_goal": request.form.get('primary_goal'),
            "time_horizon_years": int(request.form.get('time_horizon_years')),
            "target_amount_usd": float(request.form.get('target_amount_usd')),
            "preferred_channel": request.form.get('preferred_channel', 'Web'),
            "checkin_frequency": request.form.get('checkin_frequency'),
            "session_duration_min": int(request.form.get('session_duration_min', 45))
        }
        
        # Call enhanced API
        response = requests.post(
            f"{API_BASE_URL}/predict",
            json=client_data,
            headers={"Content-Type": "application/json"},
            timeout=60
        )
        
        if response.status_code == 200:
            result = response.json()
            return jsonify({
                "success": True,
                "data": result
            })
        else:
            return jsonify({
                "success": False,
                "error": f"API Error: {response.status_code}",
                "details": response.text
            }), response.status_code
            
    except ValueError as e:
        logger.error(f"Validation error: {str(e)}")
        return jsonify({
            "success": False,
            "error": "Invalid input data",
            "details": str(e)
        }), 400
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        return jsonify({
            "success": False,
            "error": "Prediction failed",
            "details": str(e)
        }), 500

@app.route('/api/sample-clients')
def sample_clients():
    """Get sample client profiles for testing"""
    clients = [
        {
            "name": "Conservative Investor",
            "data": {
                "age": 55,
                "employment_status": "Salaried",
                "annual_income_usd": 120000,
                "marital_status": "Married",
                "dependents_count": 2,
                "credit_score": 750,
                "total_debt_usd": 50000,
                "monthly_expenses_usd": 6000,
                "emergency_fund_months": 8,
                "investment_portfolio_usd": 200000,
                "primary_goal": "Retirement",
                "time_horizon_years": 10,
                "target_amount_usd": 1000000,
                "checkin_frequency": "Quarterly",
                "session_duration_min": 30
            }
        },
        {
            "name": "Aggressive Growth Seeker",
            "data": {
                "age": 28,
                "employment_status": "Self-Employed",
                "annual_income_usd": 150000,
                "marital_status": "Single",
                "dependents_count": 0,
                "credit_score": 680,
                "total_debt_usd": 10000,
                "monthly_expenses_usd": 4000,
                "emergency_fund_months": 3,
                "investment_portfolio_usd": 25000,
                "primary_goal": "Wealth Accumulation",
                "time_horizon_years": 35,
                "target_amount_usd": 5000000,
                "checkin_frequency": "Monthly",
                "session_duration_min": 60
            }
        },
        {
            "name": "Balanced Planner",
            "data": {
                "age": 35,
                "employment_status": "Salaried",
                "annual_income_usd": 85000,
                "marital_status": "Married",
                "dependents_count": 2,
                "credit_score": 720,
                "total_debt_usd": 25000,
                "monthly_expenses_usd": 4500,
                "emergency_fund_months": 4,
                "investment_portfolio_usd": 50000,
                "primary_goal": "Retirement",
                "time_horizon_years": 25,
                "target_amount_usd": 1500000,
                "checkin_frequency": "Quarterly",
                "session_duration_min": 45
            }
        }
    ]
    return jsonify(clients)

@app.route('/api/stats')
def api_stats():
    """Get API statistics"""
    try:
        response = requests.get(f"{API_BASE_URL}/stats", timeout=5)
        return jsonify(response.json()), response.status_code
    except Exception as e:
        logger.error(f"API stats failed: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/static/js/<path:filename>')
def serve_js(filename):
    """Serve static JavaScript files for modular UI"""
    return send_from_directory('static/js', filename)

# Error handlers
@app.errorhandler(404)
def not_found(error):
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    return render_template('500.html'), 500

if __name__ == '__main__':
    print("Starting Trust-Aware Financial Advisor - Modern Web UI")
    print("=" * 60)
    print("Features:")
    print("  [NEW] Enhanced API Integration")
    print("  [NEW] Trust-Aware Analysis")
    print("  [NEW] AI-Powered Recommendations")
    print("  [NEW] Real-Time Market Data")
    print("  [NEW] SHAP/LIME Explainability")
    print("  [NEW] Ethical Safeguards")
    print("  [NEW] Modern Responsive Design")
    print("  [NEW] Interactive Visualizations")
    print("\nWeb UI available at: http://localhost:5000")
    print("API Server should be running at: http://localhost:8004")
    print("Open your browser and navigate to: http://localhost:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
