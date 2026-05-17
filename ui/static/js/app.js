/**
 * Trust-Aware Financial Advisor - Alpine.js Application
 * 
 * This file contains the main application logic for the financial advisor UI.
 * It handles:
 * - State management
 * - API interactions
 * - UI behavior
 * - Feedback and learning system
 */

function financialAdvisor() {
    return {
        // ==========================================
        // STATE
        // ==========================================
        
        activeTab: 'input',
        apiStatus: 'checking',
        llmStatus: 'checking',
        llmShowStatus: true,
        isLoading: false,
        showHelp: false,
        showFeedbackModal: false,
        isSubmittingFeedback: false,
        submittingButton: null,
        selectedProfile: null,
        devMode: false,
        
        // Pending feedback for modal
        pendingFeedback: {
            recommendationId: null,
            recommendationTitle: '',
            feedbackType: '',
            rating: 3,
            comment: ''
        },
        
        // Form Data (10 Parameters)
        formData: {
            client_id: 'CLIENT_001',
            age: 35,
            annual_income_usd: 85000,
            total_debt_usd: 25000,
            investment_portfolio_usd: 50000,
            time_horizon_years: 25,
            employment_status: 'Salaried',
            primary_goal: 'Retirement',
            dependents_count: 2,
            credit_score: 750
        },

        currentClientId: null,

        // Toast notifications
        toast: {
            show: false,
            message: '',
            type: 'success'
        },
        
        // Predictions
        hasPredictions: false,
        predictions: {},
        uncertainties: {},
        recommendations: [],
        aiExplanation: { risk: '', uncertainty: '', recommendations: '' },
        recommendationsSource: 'fallback', // 'openai' or 'fallback'

        // Loading States
        loadingStates: {
            predictions: false,
            explainability: false,
            aiRecommendations: false,
            aiExplanations: false,
            learning: false
        },

        // Explainability
        hasExplainability: false,
        explainability: {
            features: [],
            lime: { supporting: [], contradicting: [] },
            transparency_score: 0,
            method: '',
            confidence: '',
            explainability_level: ''
        },
        
        // Dialogue
        dialogueSession: null,
        chatMessages: [],
        chatInput: '',
        isTyping: false,
        feedbackContext: null,
        llmEnabled: false,
        showChatHistory: false,
        expandedSessionChat: null,
        sessionChatHistory: {},  // Maps sessionId -> chatMessages array
        currentPredictionSessionId: null,  // Track the prediction session for chat linking
        quickQuestions: [
            'What will be my investment value after the time horizon with expected returns?',
            'How should I diversify my lump sum investment across different asset classes?',
            'Should I invest the entire amount at once or use dollar-cost averaging strategy?',
            'Should I pay off my debt first or invest my lump sum surplus income?',
            'How will inflation impact my investment returns over the time horizon?',
            'What milestones should I track to ensure I am on track to meet my financial goal?',
            'How often should I rebalance my portfolio to maintain target allocation?',
            'What happens to my portfolio if the market drops 20% in the first year?'
        ],
        
        // Learning System
        learningData: null,
        feedbackHistory: [],
        sessionHistory: [],
        
        // Test Profiles (12 profiles embedded)
        testProfiles: [
            { id: 'conservative_young', name: 'Conservative Young Saver', description: 'Age 25, Income $60k, Low risk tolerance', data: { client_id: 'CLIENT_001', age: 25, annual_income_usd: 60000, total_debt_usd: 20000, investment_portfolio_usd: 10000, time_horizon_years: 35, employment_status: 'Salaried', primary_goal: 'Retirement', dependents_count: 0, credit_score: 750 } },
            { id: 'moderate_mid', name: 'Moderate Mid-Career', description: 'Age 40, Income $95k, Balanced approach', data: { client_id: 'CLIENT_002', age: 40, annual_income_usd: 95000, total_debt_usd: 150000, investment_portfolio_usd: 120000, time_horizon_years: 20, employment_status: 'Salaried', primary_goal: 'Wealth Accumulation', dependents_count: 2, credit_score: 720 } },
            { id: 'aggressive_builder', name: 'Aggressive Wealth Builder', description: 'Age 35, Income $200k, High growth focus', data: { client_id: 'CLIENT_003', age: 35, annual_income_usd: 200000, total_debt_usd: 50000, investment_portfolio_usd: 300000, time_horizon_years: 25, employment_status: 'Self-Employed', primary_goal: 'Wealth Builder', dependents_count: 1, credit_score: 780 } },
            { id: 'retired_conservative', name: 'Retired Conservative', description: 'Age 65, Income $45k, Capital preservation', data: { client_id: 'CLIENT_004', age: 65, annual_income_usd: 45000, total_debt_usd: 0, investment_portfolio_usd: 500000, time_horizon_years: 15, employment_status: 'Retired', primary_goal: 'Wealth Preservation', dependents_count: 0, credit_score: 800 } },
            { id: 'high_debt_stressed', name: 'High Debt Stress', description: 'Age 38, Income $120k, High debt burden', data: { client_id: 'CLIENT_005', age: 38, annual_income_usd: 120000, total_debt_usd: 350000, investment_portfolio_usd: 25000, time_horizon_years: 22, employment_status: 'Salaried', primary_goal: 'Debt Reduction', dependents_count: 3, credit_score: 650 } },
            { id: 'young_aggressive', name: 'Young Aggressive Investor', description: 'Age 28, Income $80k, High risk tolerance', data: { client_id: 'CLIENT_006', age: 28, annual_income_usd: 80000, total_debt_usd: 15000, investment_portfolio_usd: 5000, time_horizon_years: 32, employment_status: 'Salaried', primary_goal: 'Wealth Builder', dependents_count: 0, credit_score: 740 } },
            { id: 'family_wise', name: 'Family Wise Planner', description: 'Age 45, Income $110k, Family focused', data: { client_id: 'CLIENT_007', age: 45, annual_income_usd: 110000, total_debt_usd: 200000, investment_portfolio_usd: 180000, time_horizon_years: 18, employment_status: 'Salaried', primary_goal: 'Retirement', dependents_count: 2, credit_score: 760 } },
            { id: 'entrepreneur_risk', name: 'Entrepreneur Risk Taker', description: 'Age 42, Income $180k, Business owner', data: { client_id: 'CLIENT_008', age: 42, annual_income_usd: 180000, total_debt_usd: 100000, investment_portfolio_usd: 250000, time_horizon_years: 20, employment_status: 'Self-Employed', primary_goal: 'Tax Optimization', dependents_count: 1, credit_score: 710 } },
            { id: 'late_starter', name: 'Late Starter Cautious', description: 'Age 52, Income $75k, Cautious approach', data: { client_id: 'CLIENT_009', age: 52, annual_income_usd: 75000, total_debt_usd: 50000, investment_portfolio_usd: 80000, time_horizon_years: 13, employment_status: 'Salaried', primary_goal: 'Retirement', dependents_count: 0, credit_score: 730 } },
            { id: 'high_net_worth', name: 'High Net Worth Individual', description: 'Age 50, Income $500k, Tax optimization', data: { client_id: 'CLIENT_010', age: 50, annual_income_usd: 500000, total_debt_usd: 0, investment_portfolio_usd: 2000000, time_horizon_years: 20, employment_status: 'Self-Employed', primary_goal: 'Tax Optimization', dependents_count: 2, credit_score: 820 } },
            { id: 'recent_grad', name: 'Recent Graduate', description: 'Age 23, Income $45k, High student debt', data: { client_id: 'CLIENT_011', age: 23, annual_income_usd: 45000, total_debt_usd: 80000, investment_portfolio_usd: 0, time_horizon_years: 40, employment_status: 'Salaried', primary_goal: 'Debt Reduction', dependents_count: 0, credit_score: 680 } },
            { id: 'balanced_family', name: 'Balanced Family Portfolio', description: 'Age 48, Income $85k, Balanced goals', data: { client_id: 'CLIENT_012', age: 48, annual_income_usd: 85000, total_debt_usd: 120000, investment_portfolio_usd: 150000, time_horizon_years: 17, employment_status: 'Salaried', primary_goal: 'Wealth Accumulation', dependents_count: 2, credit_score: 745 } }
        ],
        
        // ==========================================
        // COMPUTED PROPERTIES
        // ==========================================
        
        get isFormValid() {
            return this.formData.client_id &&
                   this.formData.client_id.trim() !== '' &&
                   this.formData.age &&
                   this.formData.annual_income_usd &&
                   this.formData.employment_status &&
                   this.formData.primary_goal;
        },

        get riskLevel() {
            const risk = this.adjustedPredictions.risk_tolerance || 5;
            if (risk <= 4) return { level: 'Conservative', color: 'text-green-600', bg: 'bg-green-100' };
            if (risk <= 5.8) return { level: 'Moderate', color: 'text-yellow-600', bg: 'bg-yellow-100' };
            return { level: 'Aggressive', color: 'text-red-600', bg: 'bg-red-100' };
        },

        // Compute adjusted predictions based on active learning patterns
        get adjustedPredictions() {
            const adjusted = { ...this.predictions };
            const patterns = this.learningData?.active_patterns || [];
            
            patterns.forEach(pattern => {
                if (pattern.attribute_name && pattern.adjusted_value !== undefined) {
                    // Map attribute names to prediction keys
                    const keyMap = {
                        'risk_tolerance': 'risk_tolerance',
                        'trust_in_institutions': 'trust_in_institutions',
                        'user_satisfaction': 'user_satisfaction'
                    };
                    
                    const key = keyMap[pattern.attribute_name];
                    if (key && adjusted[key] !== undefined) {
                        adjusted[key] = adjusted[key] + pattern.adjusted_value;
                        // Clamp values to valid ranges
                        if (key === 'user_satisfaction') {
                            adjusted[key] = Math.max(1, Math.min(5, adjusted[key]));
                        } else {
                            adjusted[key] = Math.max(1, Math.min(10, adjusted[key]));
                        }
                    }
                }
            });
            
            return adjusted;
        },

        // ==========================================
        // LIFECYCLE
        // ==========================================
        
        init() {
            this.checkApiStatus();
            this.checkLlmStatus();
            this.checkDevMode();
            
            // Load session chat history from localStorage
            this.loadSessionChatHistoryFromStorage();
            
            this.$watch('activeTab', (value) => {
                console.log('[WATCH] activeTab changed to:', value);
                const learningTab = document.getElementById('learningTab');
                if (learningTab) {
                    learningTab.style.display = value === 'learning' ? 'block' : 'none';
                }
                // Load learning data when tab is opened
                if (value === 'learning') {
                    this.loadLearningData();
                }
                // Initialize dialogue when tab is opened
                if (value === 'dialogue') {
                    // Load session history so we can link chat to correct session
                    this.loadLearningData();
                    if (this.chatMessages.length === 0 && !this.dialogueSession) {
                        this.startDialogue();
                    }
                }
            });
            
            // Watch chatMessages to continuously save to session history
            this.$watch('chatMessages', (value) => {
                if (this.dialogueSession?.id && value.length > 0) {
                    // Find the session ID to save to
                    let sessionIdToUse = this.currentPredictionSessionId;
                    
                    // If no prediction session ID, find most recent session for this client
                    if (!sessionIdToUse) {
                        const clientId = this.currentClientId || this.formData?.client_id;
                        if (clientId && this.sessionHistory && this.sessionHistory.length > 0) {
                            const recentSession = this.sessionHistory
                                .filter(s => s.client_id === clientId)
                                .sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0))[0];
                            if (recentSession) {
                                sessionIdToUse = recentSession.id;
                            }
                        }
                    }
                    
                    // Fallback to dialogue session ID if still no session found
                    if (!sessionIdToUse) {
                        sessionIdToUse = this.dialogueSession?.id;
                    }
                    
                    if (sessionIdToUse) {
                        this.saveSessionChatMessages(sessionIdToUse);
                    }
                }
            }, { deep: true });
            
            // Add professional greeting message only if chat is empty
            if (this.chatMessages.length === 0) {
                this.chatMessages.push({
                    id: Date.now(),
                    type: 'system',
                    text: "Hi, my name is Sagar, your personal financial advisor. How can I assist you today?",
                    timestamp: new Date().toLocaleTimeString()
                });
            }
        },

        // ==========================================
        // API STATUS CHECKS
        // ==========================================
        
        async checkApiStatus() {
            try {
                const response = await fetch('http://localhost:8004/health');
                this.apiStatus = response.ok ? 'online' : 'offline';
            } catch {
                this.apiStatus = 'offline';
            }
        },

        async checkLlmStatus() {
            try {
                const response = await fetch('http://localhost:8004/llm/status');
                if (response.ok) {
                    const data = await response.json();
                    this.llmStatus = data.status === 'enabled' ? 'enabled' : 'disabled';
                    this.llmEnabled = data.status === 'enabled' && data.available;
                    this.llmShowStatus = data.show_status !== false; // default to true if not specified
                    console.log('[UI] LLM status:', this.llmStatus, 'Model:', data.model, 'Enabled:', this.llmEnabled, 'ShowStatus:', this.llmShowStatus);
                } else {
                    this.llmStatus = 'disabled';
                    this.llmEnabled = false;
                    this.llmShowStatus = true;
                }
            } catch (error) {
                console.log('[UI] Could not check LLM status:', error);
                this.llmStatus = 'disabled';
                this.llmEnabled = false;
                this.llmShowStatus = true;
            }
        },

        async checkDevMode() {
            try {
                const response = await fetch('http://localhost:8004/admin/dev-mode-status');
                if (response.ok) {
                    const data = await response.json();
                    this.devMode = data.dev_mode || false;
                    console.log('[UI] DEV_MODE status:', this.devMode);
                }
            } catch (error) {
                console.log('[UI] Could not check DEV_MODE status:', error);
                this.devMode = false;
            }
        },

        // ==========================================
        // FORM HANDLING
        // ==========================================
        
        loadTestProfile(profile) {
            this.selectedProfile = profile.id;
            this.formData = { ...profile.data };
        },
        
        clearForm() {
            this.selectedProfile = null;
            this.formData = {
                client_id: 'CLIENT_001', age: 35, annual_income_usd: 85000,
                total_debt_usd: 25000, investment_portfolio_usd: 50000,
                time_horizon_years: 25, employment_status: 'Salaried',
                primary_goal: 'Retirement', dependents_count: 2, credit_score: 750
            };
        },

        // ==========================================
        // PREDICTIONS
        // ==========================================
        
        async submitPrediction() {
            if (!this.isFormValid) return;
            
            this.hasExplainability = false;
            this.explainability = { features: [], lime: { supporting: [], contradicting: [] }, transparency_score: 0, method: '', confidence: '', explainability_level: '' };
            this.dialogueSession = null;
            this.chatMessages = [];
            // Add greeting message for new session
            this.chatMessages.push({
                id: Date.now(),
                type: 'system',
                text: "Hi, my name is Sagar, your personal financial advisor. How can I assist you today?",
                timestamp: new Date().toLocaleTimeString()
            });
            this.aiExplanation = { risk: '', uncertainty: '', recommendations: '' };

            // Clear learning data from previous client to ensure clean state
            this.learningData = null;
            this.feedbackHistory = [];
            this.sessionHistory = [];

            this.isLoading = true;
            this.loadingStates.predictions = true;

            try {
                const numericFields = ['age', 'annual_income_usd', 'total_debt_usd', 'investment_portfolio_usd',
                                      'time_horizon_years', 'dependents_count', 'credit_score'];
                const processedFormData = { ...this.formData };
                numericFields.forEach(field => {
                    if (processedFormData[field] !== undefined && processedFormData[field] !== '') {
                        processedFormData[field] = Number(processedFormData[field]);
                    }
                });
                console.log('[UI] Submitting prediction with data:', processedFormData);

                const quickResponse = await fetch('http://localhost:8004/predict/quick', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(processedFormData)
                });

                if (!quickResponse.ok) throw new Error('Prediction failed');

                const quickData = await quickResponse.json();
                this.currentClientId = quickData.client_id || processedFormData.client_id;
                console.log('[UI] Client ID from API:', this.currentClientId);

                this.predictions = quickData.predictions || {};
                this.uncertainties = quickData.uncertainties || {};
                this.recommendations = quickData.recommendations || [];
                console.log('[UI] Initial recommendations from /predict/quick:', this.recommendations.map(r => ({title: r.title, risk_level: r.risk_level, expected_return: r.expected_return})));
                this.hasPredictions = true;
                
                // Track prediction session ID for chat linking
                this.currentPredictionSessionId = quickData.session_id || quickData.prediction_session_id || null;
                console.log('[UI] Prediction session ID:', this.currentPredictionSessionId);

                this.generateAiExplanations(quickData);

                this.activeTab = 'predictions';
                this.isLoading = false;
                this.loadingStates.predictions = false;

                this.loadingStates.explainability = true;
                this.loadingStates.aiRecommendations = true;

                // Load learning data first, then check if we need to reload recommendations with adjusted values
                this.loadLearningData().then(() => {
                    console.log('[UI] Learning data loaded, checking for adjustments...');
                    const hasAdjustments = this.learningData?.active_patterns?.length > 0;
                    
                    if (hasAdjustments) {
                        console.log('[UI] Adjustments found! Regenerating recommendations with adjusted predictions...');
                        console.log('[UI] Original risk:', this.predictions.risk_tolerance, 'Adjusted:', this.adjustedPredictions.risk_tolerance);
                        
                        // Reload explainability and recommendations with adjusted predictions
                        return Promise.all([
                            this.loadExplainability(quickData, processedFormData, true), // true = use adjusted
                            this.loadEnhancedRecommendations(quickData, processedFormData, true) // true = use adjusted
                        ]).then(() => {
                            console.log('[UI] Regenerated content with adjusted predictions');
                        });
                    } else {
                        // No adjustments, load normally
                        return Promise.all([
                            this.loadExplainability(quickData, processedFormData),
                            this.loadEnhancedRecommendations(quickData, processedFormData, false)
                        ]);
                    }
                }).then(() => {
                    console.log('Background loading complete');
                    // Regenerate AI explanations with potentially adjusted predictions
                    console.log('[UI] Regenerating AI explanations with final predictions:', this.adjustedPredictions);
                    this.generateAiExplanations({
                        predictions: this.adjustedPredictions,
                        uncertainties: this.uncertainties
                    });
                }).catch(err => {
                    console.log('Background loading errors (non-critical):', err);
                });

            } catch (error) {
                console.error('Prediction error:', error);
                alert('Failed to get predictions. Please try again.');
                this.isLoading = false;
                this.loadingStates.predictions = false;
            }
        },

        async loadExplainability(quickData, processedFormData, useAdjusted = false) {
            this.loadingStates.explainability = true;
            const clientData = processedFormData || this.formData;
            // Use adjusted predictions if available and requested
            const predictionsToUse = useAdjusted ? (this.adjustedPredictions || this.predictions) : this.predictions;
            console.log('[UI] Loading explainability with predictions:', predictionsToUse, 'adjusted:', useAdjusted);
            try {
                const response = await fetch('http://localhost:8004/explainability/shap', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        client_id: quickData?.client_id || this.currentClientId || 'user_' + Date.now(),
                        client_data: clientData,
                        predictions: predictionsToUse,
                        target: 'risk_tolerance'
                    })
                });

                if (!response.ok) {
                    console.error('[UI] Explainability API error:', response.status, response.statusText);
                    throw new Error('Explainability failed');
                }

                const data = await response.json();
                console.log('[UI] Explainability response:', data);

                if (data.explanations && data.explanations.risk_tolerance) {
                    const exp = data.explanations.risk_tolerance;
                    console.log('[UI] Setting explainability with features:', exp.shap_analysis?.feature_contributions);
                    const debt = Number(clientData.total_debt_usd) || 0;
                    const portfolio = Number(clientData.investment_portfolio_usd) || 0;
                    const income = Number(clientData.annual_income_usd) || 1;
                    const portfolioRatio = portfolio / income;
                    const hasSignificantPortfolio = portfolioRatio >= 1.0;
                    
                    let defaultContradicting, defaultSupporting;
                    if (debt > 0 && !hasSignificantPortfolio) {
                        defaultContradicting = ['Debt Level'];
                        defaultSupporting = ['Age', 'Time Horizon'];
                    } else if (debt > 0 && hasSignificantPortfolio) {
                        defaultContradicting = ['Debt Level'];
                        defaultSupporting = ['Portfolio Value', 'Age'];
                    } else if (debt === 0 && !hasSignificantPortfolio) {
                        defaultContradicting = ['Low Investment'];
                        defaultSupporting = ['Age', 'Time Horizon'];
                    } else {
                        defaultContradicting = [];
                        defaultSupporting = ['Strong Financial Position', 'Portfolio Value', 'Age', 'Time Horizon'];
                    }
                    const rawScore = data.transparency_score || 0;
                    const explainLevel = rawScore >= 0.70 ? 'High' : rawScore >= 0.55 ? 'Medium' : 'Low';
                    console.log(`[UI DEBUG] Transparency: raw=${rawScore}, level=${explainLevel}, contradicting=${JSON.stringify(defaultContradicting)}`);
                    
                    this.explainability = {
                        features: this.processFeatures(exp.shap_analysis?.feature_contributions || {}),
                        lime: {
                            supporting: exp.lime_explanation?.supporting_features || defaultSupporting,
                            contradicting: exp.lime_explanation?.contradicting_features || defaultContradicting
                        },
                        transparency_score: rawScore.toFixed(2),
                        method: this.formatMethodName(data.method) || 'Hybrid Analysis',
                        confidence: this.formatConfidence(exp.confidence_level) || 'medium',
                        explainability_level: explainLevel
                    };
                    this.hasExplainability = true;
                    console.log('[UI] Explainability set:', this.explainability);

                    this.$nextTick(() => {
                        this.renderShapWaterfall();
                    });
                } else {
                    console.warn('[UI] No explanations in response:', data);
                }
            } catch (error) {
                console.error('[UI] Explainability error:', error);
                const debt = Number(clientData.total_debt_usd) || 0;
                const portfolio = Number(clientData.investment_portfolio_usd) || 0;
                const income = Number(clientData.annual_income_usd) || 1;
                const portfolioRatio = portfolio / income;
                const hasSignificantPortfolio = portfolioRatio >= 1.0;
                
                let defaultContradicting, defaultSupporting;
                if (debt > 0 && !hasSignificantPortfolio) {
                    defaultContradicting = ['Debt Level'];
                    defaultSupporting = ['Age', 'Time Horizon'];
                } else if (debt > 0 && hasSignificantPortfolio) {
                    defaultContradicting = ['Debt Level'];
                    defaultSupporting = ['Portfolio Value', 'Age'];
                } else if (debt === 0 && !hasSignificantPortfolio) {
                    defaultContradicting = ['Low Investment'];
                    defaultSupporting = ['Age', 'Time Horizon'];
                } else {
                    defaultContradicting = [];
                    defaultSupporting = ['Strong Financial Position', 'Portfolio Value', 'Age', 'Time Horizon'];
                }
                
                const transparencyScore = 0.60;
                this.explainability = {
                    features: this.getFallbackFeatures(),
                    lime: { supporting: defaultSupporting, contradicting: defaultContradicting },
                    transparency_score: transparencyScore.toFixed(2),
                    method: 'fallback',
                    confidence: 'low',
                    explainability_level: 'Low'
                };
                this.hasExplainability = true;
            } finally {
                this.loadingStates.explainability = false;
            }
        },

        async loadEnhancedRecommendations(quickData, processedFormData, useAdjusted = false) {
            this.loadingStates.aiRecommendations = true;
            const clientData = processedFormData || quickData?.client_data || this.formData;
            // Use adjusted predictions if available and requested
            const predictionsToUse = useAdjusted ? (this.adjustedPredictions || this.predictions) : this.predictions;

            console.log('[UI] Sending to /recommendations/enhanced:', {
                risk_tolerance: predictionsToUse?.risk_tolerance,
                trust: predictionsToUse?.trust_in_institutions,
                client_id: quickData?.client_id || this.currentClientId || this.formData.client_id
            });
            
            try {
                const response = await fetch('http://localhost:8004/recommendations/enhanced', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        client_id: quickData?.client_id || this.currentClientId || this.formData.client_id,
                        predictions: predictionsToUse,
                        client_data: clientData,
                        trust_confidence_analysis: quickData?.trust_confidence_analysis,
                        basic_recommendations: this.recommendations
                    })
                });

                if (!response.ok) throw new Error('Enhanced recommendations failed');

                const data = await response.json();

                // Check if recommendations are AI-generated
                const method = data.enhanced_recommendations?.method || '';
                const source = data.enhanced_recommendations?.source || '';
                this.recommendationsSource = (method.startsWith('openai_') || source === 'ai_generated') ? 'openai' : 'fallback';
                console.log(`[UI] Recommendations source: ${this.recommendationsSource} (method: ${method}, source: ${source})`);

                if (data.enhanced_recommendations?.recommendations?.length > 0) {
                    const enhanced = data.enhanced_recommendations.recommendations;
                    console.log('[UI] Raw enhanced recommendations count:', enhanced.length);
                    enhanced.forEach((r, i) => {
                        console.log(`[UI] Rec ${i}: title="${r.title}", risk_level="${r.risk_level}", expected_return="${r.expected_return}"`);
                    });

                    // Filter for valid recommendations (must have title and description or rationale)
                    const validRecs = enhanced.filter(r => r.title && r.title.trim() !== '' &&
                                                         (r.description || r.rationale));

                    // Add description fallback if missing
                    validRecs.forEach(r => {
                        if (!r.description) {
                            r.description = r.rationale || 'AI-generated recommendation';
                        }
                    });

                    if (validRecs.length > 0) {
                        console.log('[UI] BEFORE: Current recommendations:', this.recommendations.map(r => ({title: r.title, risk_level: r.risk_level})));
                        console.log('[UI] Setting recommendations to:', validRecs.map(r => ({title: r.title, risk_level: r.risk_level, expected_return: r.expected_return})));
                        this.recommendations = [...validRecs]; // Force new array reference
                        console.log('[UI] AFTER: Updated recommendations:', this.recommendations.map(r => ({title: r.title, risk_level: r.risk_level})));
                        // Force Alpine.js reactivity update
                        this.$nextTick(() => {
                            console.log('[UI] After $nextTick - recommendations:', this.recommendations.map(r => ({title: r.title, risk_level: r.risk_level})));
                        });
                    } else {
                        console.log('[UI] No valid recommendations after filtering. Enhanced:', enhanced.map(r => ({title: r.title, hasDesc: !!r.description, hasRationale: !!r.rationale})));
                    }

                    if (validRecs[0]?.rationale) {
                        this.aiExplanation.recommendations = `Based on your profile, the AI recommends: ${validRecs.slice(0, 3).map(r => r.title).join(', ')}. ${validRecs[0].rationale || ''}`;
                    }
                } else {
                    console.log('[UI] No enhanced recommendations in response:', data);
                }
            } catch (error) {
                console.error('Enhanced recommendations error:', error);
            } finally {
                this.loadingStates.aiRecommendations = false;
            }
        },
        
        generateAiExplanations(data) {
            const risk = this.adjustedPredictions.risk_tolerance || 0;
            const trust = this.adjustedPredictions.trust_in_institutions || 0;
            const satisfaction = this.adjustedPredictions.user_satisfaction || 0;
            const hasAdjustments = this.learningData?.active_patterns?.length > 0;
            console.log(`[UI] generateAiExplanations called - Risk: ${risk.toFixed(2)}, Trust: ${trust.toFixed(2)}, Has adjustments: ${hasAdjustments}`);
            
            let adjustmentNote = '';
            if (hasAdjustments) {
                adjustmentNote = ` (adjusted by learning system based on ${this.learningData.active_patterns.length} active pattern${this.learningData.active_patterns.length > 1 ? 's' : ''})`;
            }
            
            if (risk <= 4) {
                this.aiExplanation.risk = `Your risk tolerance score of ${risk.toFixed(1)}${adjustmentNote} indicates a conservative approach. This is influenced by your ${this.formData.age < 30 ? 'young age giving you time to recover from market downturns' : this.formData.age > 50 ? 'closer proximity to retirement suggesting capital preservation' : 'moderate time horizon'}. Your debt-to-income ratio and investment portfolio size also support this assessment.`;
            } else if (risk <= 5.8) {
                this.aiExplanation.risk = `Your risk tolerance score of ${risk.toFixed(1)}${adjustmentNote} reflects a balanced approach. This considers your ${this.formData.time_horizon_years > 20 ? 'long investment horizon' : 'moderate time frame'}, income stability, and current portfolio allocation. The model suggests you can tolerate moderate market fluctuations.`;
            } else {
                this.aiExplanation.risk = `Your risk tolerance score of ${risk.toFixed(1)}${adjustmentNote} indicates an aggressive growth orientation. This is supported by your ${this.formData.time_horizon_years > 20 ? 'extended investment timeline' : 'career stage'}, ${this.formData.annual_income_usd > 100000 ? 'higher income capacity' : 'income stability'}, and willingness to accept higher volatility for potential returns.`;
            }
            
            const riskUncertainty = this.uncertainties.risk_tolerance || 0;
            if (riskUncertainty > 0.3) {
                this.aiExplanation.uncertainty = `The model shows ${(riskUncertainty * 100).toFixed(0)}% uncertainty in your risk tolerance prediction. This elevated uncertainty stems from ${this.formData.employment_status === 'Self-Employed' ? 'variable income patterns typical of self-employment' : this.formData.total_debt_usd / this.formData.annual_income_usd > 0.5 ? 'higher debt-to-income ratio affecting stability assessment' : 'the unique combination of your financial parameters'}. More data or a dialogue session could reduce this uncertainty.`;
            } else {
                this.aiExplanation.uncertainty = `The model is ${((1 - riskUncertainty) * 100).toFixed(0)}% confident in your risk tolerance prediction. Low uncertainty is attributed to ${this.formData.employment_status === 'Salaried' ? 'stable employment income' : 'consistent financial patterns'} and ${this.formData.credit_score > 700 ? 'strong credit history' : 'reasonable financial track record'}.`;
            }
            
            this.aiExplanation.recommendations = `Based on your profile as a ${this.formData.age}-year-old ${this.formData.employment_status.toLowerCase()} with a ${this.formData.primary_goal.toLowerCase()} goal, the AI recommends: ${this.recommendations.slice(0, 3).map(r => r.title).join(', ')}. These recommendations prioritize ${risk < 4 ? 'capital preservation and steady growth' : risk < 7 ? 'balanced growth with risk management' : 'aggressive growth strategies'} aligned with your ${this.formData.time_horizon_years}-year time horizon.`;
        },
        
        processFeatures(contributions) {
            const featureNames = {
                age: 'Age',
                annual_income_usd: 'Annual Income',
                total_debt_usd: 'Total Debt',
                investment_portfolio_usd: 'Portfolio Value',
                time_horizon_years: 'Time Horizon',
                self_rated_risk: 'Self-Rated Risk',
                credit_score: 'Credit Score',
                dependents_count: 'Dependents'
            };
            
            return Object.entries(contributions)
                .map(([name, impact]) => ({
                    name,
                    display_name: featureNames[name] || name,
                    impact: parseFloat(impact) || 0
                }))
                .sort((a, b) => Math.abs(b.impact) - Math.abs(a.impact))
                .slice(0, 8);
        },
        
        formatMethodName(method) {
            const methodNames = {
                'shap_lime_hybrid': 'SHAP + LIME',
                'shap': 'SHAP Analysis',
                'lime': 'LIME Local',
                'fallback': 'Standard Analysis'
            };
            return methodNames[method] || method.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase());
        },

        formatConfidence(confidence) {
            if (confidence === undefined || confidence === null) return 'Medium';
            const num = Number(confidence);
            if (isNaN(num)) {
                const str = String(confidence).toLowerCase();
                return str.charAt(0).toUpperCase() + str.slice(1);
            }
            const normalized = num > 1 ? num / 100 : num;
            if (normalized >= 0.80) return 'High';
            if (normalized >= 0.60) return 'Medium';
            return 'Low';
        },

        renderShapWaterfall() {
            const ctx = document.getElementById('shapChart');
            if (!ctx) return;
            
            if (this.shapChartInstance) {
                this.shapChartInstance.destroy();
            }
            
            const features = this.explainability.features.slice(0, 6);
            
            this.shapChartInstance = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: features.map(f => f.display_name),
                    datasets: [{
                        label: 'Feature Impact',
                        data: features.map(f => f.impact),
                        backgroundColor: features.map(f => f.impact > 0 ? '#22c55e' : '#ef4444'),
                        borderWidth: 0
                    }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        title: {
                            display: true,
                            text: 'Feature Contributions to Prediction'
                        }
                    },
                    scales: {
                        x: {
                            title: { display: true, text: 'Impact on Prediction' },
                            grid: { color: '#e5e7eb' }
                        },
                        y: { grid: { display: false } }
                    }
                }
            });
        },

        getFallbackFeatures() {
            return [
                { name: 'age', display_name: 'Age', impact: this.formData.age < 30 ? 0.25 : this.formData.age > 50 ? -0.2 : 0.1 },
                { name: 'time_horizon', display_name: 'Time Horizon', impact: this.formData.time_horizon_years > 20 ? 0.3 : 0.15 },
                { name: 'income', display_name: 'Annual Income', impact: (this.formData.annual_income_usd / 200000) * 0.2 },
                { name: 'debt', display_name: 'Debt Ratio', impact: -(this.formData.total_debt_usd / Math.max(this.formData.annual_income_usd, 1)) * 0.15 },
                { name: 'portfolio', display_name: 'Portfolio', impact: (this.formData.investment_portfolio_usd / 100000) * 0.1 },
                { name: 'risk', display_name: 'Self-Rated Risk', impact: (this.formData.self_rated_risk - 5) * 0.05 }
            ];
        },

        async startNewDialogue() {
            // Save current chat messages to session history before clearing
            // Use the most recent prediction session ID if available
            let sessionIdToSave = this.currentPredictionSessionId;
            
            // If no prediction session ID, find most recent session for this client
            if (!sessionIdToSave) {
                const clientId = this.currentClientId || this.formData?.client_id;
                if (clientId && this.sessionHistory && this.sessionHistory.length > 0) {
                    const recentSession = this.sessionHistory
                        .filter(s => s.client_id === clientId)
                        .sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0))[0];
                    if (recentSession) {
                        sessionIdToSave = recentSession.id;
                        console.log('[UI] Found recent session to save chat:', sessionIdToSave);
                    }
                }
            }
            
            // Fallback to dialogue session ID if still no session found
            if (!sessionIdToSave && this.dialogueSession?.id) {
                sessionIdToSave = this.dialogueSession.id;
            }

            if (sessionIdToSave && this.chatMessages.length > 0) {
                console.log('[UI] Saving chat to session before starting new:', sessionIdToSave);
                this.saveSessionChatMessages(sessionIdToSave);
            }

            // Reset and clear
            this.dialogueSession = null;
            this.currentPredictionSessionId = null; // Reset for new session
            this.chatMessages = [];
            // Add greeting message for new session
            this.chatMessages.push({
                id: Date.now(),
                type: 'system',
                text: "Hi, my name is Sagar, your personal financial advisor. How can I assist you today?",
                timestamp: new Date().toLocaleTimeString()
            });
            await this.startDialogue();
        },

        async startDialogue() {
            try {
                const response = await fetch('http://localhost:8004/dialogue/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        client_id: 'user_' + Date.now(),
                        dialogue_type: 'clarification',
                        confidence_score: 1 - (this.uncertainties.risk_tolerance || 0.3),
                        trust_score: (this.predictions.trust_in_institutions || 5) / 10
                    })
                });
                
                if (!response.ok) throw new Error('Dialogue start failed');
                
                const data = await response.json();
                this.dialogueSession = {
                    id: data.session_id,
                    progress: data.progress?.progress_percentage || 0,
                    complete: false
                };
                
                // No automatic message - chat stays empty until user sends a message
            } catch (error) {
                console.error('Dialogue error:', error);
                // No fallback message - chat stays empty
            }
        },

        async sendChatMessage() {
            if (!this.chatInput.trim()) return;

            const userMessage = this.chatInput.trim();
            this.chatInput = '';

            this.chatMessages.push({
                id: Date.now(),
                type: 'user',
                text: userMessage,
                timestamp: new Date().toLocaleTimeString()
            });

            this.isTyping = true;

            // Check if LLM is enabled
            if (!this.llmEnabled) {
                // Try pre-defined quick answers first when LLM is disabled
                const quickAnswer = generateQuickAnswer(userMessage, this.formData, this.adjustedPredictions, this.recommendations);
                if (quickAnswer) {
                    setTimeout(() => {
                        this.isTyping = false;
                        this.chatMessages.push({
                            id: Date.now(),
                            type: 'system',
                            text: quickAnswer,
                            timestamp: new Date().toLocaleTimeString()
                        });
                    }, 500);
                    return;
                }
                
                // No quick answer match - show 24-48 hours message
                setTimeout(() => {
                    this.isTyping = false;
                    this.chatMessages.push({
                        id: Date.now(),
                        type: 'system',
                        text: "Thank you for your message. We will get back to you within 24-48 hours.",
                        timestamp: new Date().toLocaleTimeString()
                    });
                }, 500);
                return;
            }

            // Call LLM API
            this.callLLMAndAddResponse(userMessage);
        },

        // Helper function to call LLM and add response to chat
        async callLLMAndAddResponse(userMessage) {
            // Build chat history from current messages
            const chatHistory = this.chatMessages
                .filter(msg => msg.type !== 'error')
                .map(msg => ({
                    role: msg.type === 'user' ? 'user' : 'assistant',
                    content: msg.text
                }));
            
            try {
                const response = await this.callLLMAPI(userMessage, chatHistory);
                
                this.isTyping = false;
                this.chatMessages.push({
                    id: Date.now(),
                    type: 'system',
                    text: this.markdownToHtml(response),
                    timestamp: new Date().toLocaleTimeString()
                });
            } catch (error) {
                console.error('LLM API error:', error);
                this.isTyping = false;
                this.chatMessages.push({
                    id: Date.now(),
                    type: 'system',
                    text: "I apologize, but I'm having trouble connecting to our AI service right now. Please try again in a moment.",
                    timestamp: new Date().toLocaleTimeString()
                });
            }
            
            this.$nextTick(() => {
                const chatContainer = document.getElementById('chatMessages');
                if (chatContainer) chatContainer.scrollTop = chatContainer.scrollHeight;
            });
        },
        
        async sendChatMessage() {
            if (!this.chatInput.trim()) return;
            
            const userMessage = this.chatInput.trim();
            this.chatInput = '';
            
            this.chatMessages.push({
                id: Date.now(),
                type: 'user',
                text: userMessage,
                timestamp: new Date().toLocaleTimeString()
            });
            
            this.isTyping = true;
            
            // Check if LLM is enabled
            if (!this.llmEnabled) {
                // Try pre-defined quick answers first when LLM is disabled
                const quickAnswer = generateQuickAnswer(userMessage, this.formData, this.adjustedPredictions, this.recommendations);
                if (quickAnswer) {
                    setTimeout(() => {
                        this.isTyping = false;
                        this.chatMessages.push({
                            id: Date.now(),
                            type: 'system',
                            text: quickAnswer,
                            timestamp: new Date().toLocaleTimeString()
                        });
                        this.$nextTick(() => {
                            const chatContainer = document.getElementById('chatMessages');
                            if (chatContainer) chatContainer.scrollTop = chatContainer.scrollHeight;
                        });
                    }, 500);
                    return;
                }
                
                // No quick answer match - show 24-48 hours message
                setTimeout(() => {
                    this.isTyping = false;
                    this.chatMessages.push({
                        id: Date.now(),
                        type: 'system',
                        text: "Thank you for your message. We will get back to you within 24-48 hours.",
                        timestamp: new Date().toLocaleTimeString()
                    });
                    this.$nextTick(() => {
                        const chatContainer = document.getElementById('chatMessages');
                        if (chatContainer) chatContainer.scrollTop = chatContainer.scrollHeight;
                    });
                }, 1500);
                return;
            }
            
            // Call LLM API
            this.callLLMAndAddResponse(userMessage);
        },
        
        quickQuestion(question) {
            this.chatInput = question;
            this.sendChatMessage();
        },

        // Helpers
        
        // Filter session data to only include 10 core parameters
        filterCoreParameters(sessionData) {
            if (!sessionData) return null;
            const coreParams = [
                'client_id', 'age', 'annual_income_usd', 'total_debt_usd',
                'investment_portfolio_usd', 'time_horizon_years', 'employment_status',
                'primary_goal', 'dependents_count', 'credit_score'
            ];
            const filtered = {};
            coreParams.forEach(param => {
                if (sessionData.hasOwnProperty(param)) {
                    filtered[param] = sessionData[param];
                }
            });
            return filtered;
        },
        
        getRiskClass(risk) {
            if (risk <= 4) return 'risk-low';
            if (risk <= 5.8) return 'risk-moderate';
            return 'risk-high';
        },
        
        getRiskColor(risk) {
            if (risk <= 4) return 'text-green-600';
            if (risk <= 5.8) return 'text-yellow-600';
            return 'text-red-600';
        },
        
        getRiskLabel(risk) {
            if (risk <= 4) return 'Conservative';
            if (risk <= 5.8) return 'Moderate';
            return 'Aggressive';
        },
        
        getRiskBadgeClass(risk) {
            if (risk <= 4) return 'bg-green-100 text-green-800';
            if (risk <= 5.8) return 'bg-yellow-100 text-yellow-800';
            return 'bg-red-100 text-red-800';
        },

        getRiskProgressColor(risk) {
            if (risk <= 4) return 'bg-green-500';
            if (risk <= 5.8) return 'bg-yellow-500';
            return 'bg-red-500';
        },

        getTrustCardClass(trust) {
            if (trust <= 3.5) return 'risk-high';
            if (trust <= 6.5) return 'risk-moderate';
            return 'risk-low';
        },

        getTrustColor(trust) {
            if (trust <= 3.5) return 'text-red-600';
            if (trust <= 6.5) return 'text-yellow-600';
            return 'text-green-600';
        },

        getTrustBadgeClass(trust) {
            if (trust <= 3.5) return 'bg-red-100 text-red-800';
            if (trust <= 6.5) return 'bg-yellow-100 text-yellow-800';
            return 'bg-green-100 text-green-800';
        },

        getTrustProgressColor(trust) {
            if (trust <= 3.5) return 'bg-red-500';
            if (trust <= 6.5) return 'bg-yellow-500';
            return 'bg-green-500';
        },

        getSatisfactionCardClass(sat) {
            if (sat <= 2.5) return 'risk-high';
            if (sat <= 3.5) return 'risk-moderate';
            return 'risk-low';
        },

        getSatisfactionColor(sat) {
            if (sat <= 2.5) return 'text-red-600';
            if (sat <= 3.5) return 'text-yellow-600';
            return 'text-green-600';
        },

        getSatisfactionBadgeClass(sat) {
            if (sat <= 2.5) return 'bg-red-100 text-red-800';
            if (sat <= 3.5) return 'bg-yellow-100 text-yellow-800';
            return 'bg-green-100 text-green-800';
        },

        getSatisfactionProgressColor(sat) {
            if (sat <= 2.5) return 'bg-red-500';
            if (sat <= 3.5) return 'bg-yellow-500';
            return 'bg-green-500';
        },

        getTrustLabel(trust) {
            if (trust <= 3.5) return 'Low Trust';
            if (trust <= 6.5) return 'Moderate Trust';
            return 'High Trust';
        },

        getSatisfactionLabel(sat) {
            if (sat <= 2.5) return 'Dissatisfied';
            if (sat <= 3.5) return 'Neutral';
            return 'Satisfied';
        },
        
        getConfidenceRange(value, uncertainty) {
            if (!value || !uncertainty) return 'N/A';
            const range = uncertainty * 2;
            const min = Math.max(0, value - range);
            const max = Math.min(10, value + range);
            return `${min.toFixed(1)} - ${max.toFixed(1)}`;
        },
        
        getPriorityClass(priority) {
            const classes = {
                'High': 'bg-red-100 text-red-800',
                'Medium': 'bg-yellow-100 text-yellow-800',
                'Low': 'bg-blue-100 text-blue-800'
            };
            return classes[priority] || 'bg-gray-100 text-gray-800';
        },

        // Learning System Methods
        async loadLearningData() {
            const clientId = this.currentClientId || this.formData.client_id;
            if (!clientId) {
                console.log('[UI] No client ID available for learning data');
                return;
            }
            
            this.loadingStates.learning = true;
            console.log('[UI] Loading learning data for client:', clientId);
            
            try {
                const statsResponse = await fetch(`http://localhost:8004/learning/stats/${clientId}`);
                if (statsResponse.ok) {
                    const statsData = await statsResponse.json();
                    this.learningData = statsData;
                    console.log('[UI] Learning stats loaded:', JSON.stringify(statsData, null, 2));
                    if (statsData.active_patterns) {
                        console.log('[UI] Active patterns loaded:', statsData.active_patterns.length);
                        statsData.active_patterns.forEach((p, i) => {
                            console.log(`[UI] Pattern ${i}: ${p.attribute_name} = ${p.original_value} -> ${p.adjusted_value} (${p.adjustment_reason})`);
                        });
                    }
                } else {
                    console.log('[UI] Learning stats response not ok:', statsResponse.status);
                }
                
                const feedbackResponse = await fetch(`http://localhost:8004/learning/feedback/${clientId}?limit=20`);
                if (feedbackResponse.ok) {
                    const feedbackData = await feedbackResponse.json();
                    this.feedbackHistory = feedbackData.feedback || feedbackData.items || feedbackData.data || [];
                    console.log('[UI] Feedback history loaded:', this.feedbackHistory.length, 'items');
                    if (this.feedbackHistory.length > 0) {
                        // console.log('[UI] First feedback item:', JSON.stringify(this.feedbackHistory[0], null, 2));
                    }
                } else {
                    console.log('[UI] Feedback response not ok:', feedbackResponse.status);
                }
                
                const historyResponse = await fetch(`http://localhost:8004/learning/history/${clientId}?limit=10`);
                if (historyResponse.ok) {
                    const historyData = await historyResponse.json();
                    const sessions = historyData.sessions || historyData.items || historyData.data || [];
                    console.log('[UI] Sessions loaded from backend:', sessions.length);
                    if (sessions.length > 0) {
                        console.log('[UI] First session ID:', sessions[0].id, 'type:', typeof sessions[0].id);
                    }
                    // Filter session data to only include 10 core parameters
                    this.sessionHistory = sessions.map(session => ({
                        ...session,
                        session_data: this.filterCoreParameters(session.session_data)
                    }));
                    console.log('[UI] Session history loaded:', this.sessionHistory.length, 'sessions');
                    if (this.sessionHistory.length > 0) {
                        console.log('[UI] First session item:', JSON.stringify(this.sessionHistory[0], null, 2));
                    }
                } else {
                    console.log('[UI] Session history response not ok:', historyResponse.status);
                }
                
            } catch (error) {
                console.error('[UI] Error loading learning data:', error);
            } finally {
                this.loadingStates.learning = false;
            }
        },

        async submitFeedback(recommendationId, feedbackType, rating, comments = '') {
            const clientId = this.currentClientId || this.formData.client_id;
            if (!clientId) {
                console.error('[UI] No client ID for feedback');
                this.showToast('Error: No client ID. Please submit a prediction first.', 'error');
                return;
            }
            
            console.log('[UI] Submitting feedback:', { clientId, recommendationId, feedbackType, rating });
            
            try {
                const response = await fetch('http://localhost:8004/feedback/submit', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        client_id: clientId,
                        recommendation_id: recommendationId,
                        feedback_type: feedbackType,
                        rating: rating,
                        comments: comments
                    })
                });
                
                if (!response.ok) throw new Error('Feedback submission failed');
                
                const data = await response.json();
                console.log('[UI] Feedback submitted successfully:', data);
                
                const typeLabels = { helpful: 'Helpful', too_risky: 'Too Risky', unclear: 'Unclear', modify: 'Modify' };
                this.showToast(`Feedback recorded: ${typeLabels[feedbackType]}. Thank you!`, 'success');
                
                await this.loadLearningData();
                
                return data;
                
            } catch (error) {
                console.error('[UI] Error submitting feedback:', error);
                this.showToast('Failed to submit feedback. Please try again.', 'error');
            }
        },

        openFeedbackModal(recommendationId, feedbackType, rating) {
            // Find the full recommendation object
            const rec = this.recommendations.find(r => r.title === recommendationId) || 
                        this.recommendations[parseInt(recommendationId)] ||
                        { title: recommendationId, description: '', expected_return: '', risk_level: '', assets: [] };
            
            this.pendingFeedback = {
                recommendationId: recommendationId,
                recommendationTitle: rec.title,
                recommendationData: rec,
                feedbackType: feedbackType,
                rating: rating,
                comment: ''
            };
            this.showFeedbackModal = true;
            console.log('[UI] Feedback modal opened:', this.pendingFeedback);
        },

        async submitFeedbackOnly() {
            const { recommendationId, feedbackType, rating, comment } = this.pendingFeedback;
            
            this.isSubmittingFeedback = true;
            this.submittingButton = 'submit';
            
            try {
                const feedbackData = await this.submitFeedback(recommendationId, feedbackType, rating, comment);
                
                if (!feedbackData) {
                    throw new Error('Feedback submission failed');
                }
                
                this.showFeedbackModal = false;
                this.showToast('Thank you for your feedback!', 'success');
                await this.loadLearningData();
                
            } catch (error) {
                console.error('[UI] Error submitting feedback:', error);
                this.showToast('Failed to submit feedback. Please try again.', 'error');
            } finally {
                this.isSubmittingFeedback = false;
                this.submittingButton = null;
            }
        },

        async submitFeedbackAndDiscuss() {
            const { recommendationId, feedbackType, rating, comment } = this.pendingFeedback;
            
            if (!comment || comment.trim().length < 10) {
                this.showToast('Please provide at least 10 characters to discuss with AI assistant', 'error');
                return;
            }
            
            this.isSubmittingFeedback = true;
            this.submittingButton = 'discuss';
            
            try {
                // STEP 1: Show UI immediately - don't wait for backend
                this.showFeedbackModal = false;
                this.activeTab = 'dialogue';
                
                // Reset and create new dialogue session UI immediately
                this.dialogueSession = null;
                this.chatMessages = [];
                
                // Add initial messages to chat immediately so user sees something
                this.chatMessages.push({
                    id: Date.now(),
                    type: 'system',
                    text: "Hi, I'm Sagar, your personal financial advisor. I see you have a question about the recommendation. How can I help you?",
                    timestamp: new Date().toLocaleTimeString()
                });
                this.chatMessages.push({
                    id: Date.now() + 1,
                    type: 'user',
                    text: comment,
                    timestamp: new Date().toLocaleTimeString()
                });
                
                // Show typing indicator while we process
                this.isTyping = true;
                
                // STEP 2: Do background operations in parallel
                this.showToast('Feedback submitted! Starting AI discussion...', 'success');
                
                // Start dialogue session and submit feedback in parallel
                const [feedbackData, _] = await Promise.all([
                    this.submitFeedback(recommendationId, feedbackType, rating, comment),
                    this.startDialogue()
                ]);
                
                if (!feedbackData) {
                    throw new Error('Feedback submission failed');
                }
                
                // Load session history to ensure we have the latest session data
                await this.loadLearningData();
                console.log('[UI] Session history loaded:', this.sessionHistory.length, 'sessions');

                // Check if learning has adjusted predictions
                const hasAdjustments = this.learningData?.active_patterns?.length > 0;
                let recommendationForDiscussion = this.pendingFeedback.recommendationData;

                if (hasAdjustments) {
                    console.log('[UI] Learning adjustments detected, regenerating recommendations with adjusted predictions...');
                    console.log('[UI] Original risk:', this.predictions.risk_tolerance, 'Adjusted:', this.adjustedPredictions.risk_tolerance);

                    // Regenerate recommendations with adjusted predictions
                    await this.loadEnhancedRecommendations(null, null, true); // true = use adjusted predictions

                    // Use the first new recommendation that matches adjusted risk profile
                    if (this.recommendations.length > 0) {
                        // Find a recommendation that better matches the adjusted risk
                        const adjustedRisk = this.adjustedPredictions.risk_tolerance;
                        const matchingRec = this.recommendations.find(r =>
                            (adjustedRisk <= 4 && r.risk_level === 'Low') ||
                            (adjustedRisk > 4 && adjustedRisk <= 5.8 && r.risk_level === 'Moderate') ||
                            (adjustedRisk > 5.8 && r.risk_level === 'High')
                        ) || this.recommendations[0];

                        recommendationForDiscussion = matchingRec;
                        console.log('[UI] Using regenerated recommendation:', matchingRec.title, '(Risk:', matchingRec.risk_level + ')');
                    }
                }

                // Set up feedback context for recommendation discussion
                this.feedbackContext = {
                    recommendation: recommendationForDiscussion,
                    feedbackType: feedbackType,
                    rating: rating,
                    initialComment: comment,
                    adjustedRisk: this.adjustedPredictions.risk_tolerance,
                    originalRisk: this.predictions.risk_tolerance
                };
                
                // Save initial messages to session history (link to prediction session ID)
                let sessionIdToUse = this.currentPredictionSessionId;
                
                if (!sessionIdToUse) {
                    const clientId = this.currentClientId || this.formData.client_id;
                    const recentSession = this.sessionHistory.find(s => s.client_id === clientId);
                    if (recentSession) {
                        sessionIdToUse = recentSession.id;
                        console.log('[UI] Using most recent session from history:', sessionIdToUse);
                    }
                }
                
                if (!sessionIdToUse) {
                    sessionIdToUse = this.dialogueSession?.id;
                }
                
                if (sessionIdToUse) {
                    console.log('[UI] Saving initial messages for session:', sessionIdToUse);
                    this.saveSessionChatMessages(sessionIdToUse);
                } else {
                    console.log('[UI] ERROR: No session ID to save messages to!');
                }
                
                // Call LLM for response (typing indicator already shown)
                console.log('[UI] LLM check - llmEnabled:', this.llmEnabled, 'type:', typeof this.llmEnabled);
                if (this.llmEnabled) {
                    console.log('[UI] LLM is enabled, calling API...');
                    try {
                        const message = `Feedback: ${comment} (Type: ${feedbackType})`;
                        const response = await this.callLLMAPI(message, []);
                        this.isTyping = false;
                        this.chatMessages.push({
                            id: Date.now(),
                            type: 'system',
                            text: this.markdownToHtml(response),
                            timestamp: new Date().toLocaleTimeString()
                        });
                    } catch (error) {
                        console.error('LLM API error:', error);
                        this.isTyping = false;
                        this.chatMessages.push({
                            id: Date.now(),
                            type: 'system',
                            text: "I understand your feedback. I'm here to discuss this recommendation with you. What specific questions do you have?",
                            timestamp: new Date().toLocaleTimeString()
                        });
                    }
                    this.$nextTick(() => {
                        const chatContainer = document.getElementById('chatMessages');
                        if (chatContainer) chatContainer.scrollTop = chatContainer.scrollHeight;
                    });
                } else {
                    // LLM disabled - try pre-defined answers first
                    const quickAnswer = generateQuickAnswer(comment, this.formData, this.adjustedPredictions, this.recommendations);
                    if (quickAnswer) {
                        setTimeout(() => {
                            this.isTyping = false;
                            this.chatMessages.push({
                                id: Date.now(),
                                type: 'system',
                                text: quickAnswer,
                                timestamp: new Date().toLocaleTimeString()
                            });
                        }, 500);
                    } else {
                        // No quick answer match - show 24-48 hours message
                        setTimeout(() => {
                            this.isTyping = false;
                            this.chatMessages.push({
                                id: Date.now(),
                                type: 'system',
                                text: "Thank you for your message. We will get back to you within 24-48 hours.",
                                timestamp: new Date().toLocaleTimeString()
                            });
                        }, 1500);
                    }
                }
                
                await this.loadLearningData();
                
            } catch (error) {
                console.error('[UI] Error in submitFeedbackAndDiscuss:', error);
                this.showToast('Failed to process feedback. Please try again.', 'error');
            } finally {
                this.isSubmittingFeedback = false;
                this.submittingButton = null;
            }
        },

        async startContextualDialogue(feedbackData, userComment) {
            console.log('[UI] Starting contextual dialogue with feedback:', feedbackData);
            
            const clientId = this.currentClientId || this.formData.client_id;
            const { feedback_type, recommendation_id, rating } = feedbackData;
            
            // Save current session's chat messages before clearing
            if (this.dialogueSession?.id && this.chatMessages.length > 0) {
                this.saveSessionChatMessages(this.dialogueSession.id);
            }
            
            this.chatMessages = [];
            // Add greeting message for new session
            this.chatMessages.push({
                id: Date.now(),
                type: 'system',
                text: "Hi, my name is Sagar, your personal financial advisor. How can I assist you today?",
                timestamp: new Date().toLocaleTimeString()
            });
            this.isTyping = true;
            
            try {
                const response = await fetch('http://localhost:8004/dialogue/start', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        client_id: clientId,
                        dialogue_type: 'feedback_followup',
                        confidence_score: 1 - (this.uncertainties.risk_tolerance || 0.3),
                        trust_score: (this.predictions.trust_in_institutions || 5) / 10,
                        feedback_context: {
                            recommendation_id: recommendation_id,
                            feedback_type: feedback_type,
                            rating: rating,
                            user_comment: userComment,
                            predictions: this.predictions,
                            uncertainties: this.uncertainties,
                            client_data: this.formData
                        }
                    })
                });
                
                if (!response.ok) throw new Error('Dialogue start failed');
                
                const data = await response.json();
                this.dialogueSession = {
                    id: data.session_id,
                    progress: data.progress?.progress_percentage || 0,
                    complete: false
                };
                
                // No automatic message - chat stays empty until user sends a message
                
            } catch (error) {
                console.error('[UI] Error starting contextual dialogue:', error);
                // No fallback message - chat stays empty
            } finally {
                this.isTyping = false;
            }
        },

        async clearDatabase() {
            if (!confirm('WARNING: This will delete ALL learning data, feedback, and session history.\n\nAre you sure you want to continue?')) {
                return;
            }
            
            try {
                const response = await fetch('http://localhost:8004/admin/clear-database', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' }
                });
                
                if (!response.ok) throw new Error('Failed to clear database');
                
                const data = await response.json();
                this.showToast(`Database cleared: ${data.total_deleted} records deleted. Note: Restart API server for session IDs to reset to 1.`, 'success');
                
                // Clear local session history
                this.sessionHistory = [];
                this.feedbackHistory = [];
                this.learningData = null;
                
                await this.loadLearningData();
                
            } catch (error) {
                console.error('[UI] Error clearing database:', error);
                this.showToast('Failed to clear database', 'error');
            }
        },

        // Clear local chat history
        clearChatHistory() {
            if (!confirm('Clear all chat history from local storage?\n\nThis will remove old chat messages but keep your session data.')) {
                return;
            }
            
            // Clear localStorage chat history
            localStorage.removeItem('sessionChatHistory');
            this.sessionChatHistory = {};
            
            // Reset current chat
            this.chatMessages = [];
            
            this.showToast('Chat history cleared successfully', 'success');
            console.log('[UI] Chat history cleared');
        },

        // LLM API integration - calls backend chat endpoint with full context
        async callLLMAPI(userMessage, chatHistory = []) {
            console.log('[LLM] Sending chat request for message:', userMessage.substring(0, 100) + '...');
            
            try {
                const clientId = this.currentClientId || this.formData.client_id || 'unknown';
                
                // Build request payload with full context
                const adjustedPreds = this.adjustedPredictions;
                console.log('[LLM] Using predictions - Original:', this.predictions);
                console.log('[LLM] Using predictions - Adjusted:', adjustedPreds);
                console.log('[LLM] Adjustments applied:', adjustedPreds.risk_tolerance !== this.predictions.risk_tolerance || adjustedPreds.trust_in_institutions !== this.predictions.trust_in_institutions);
                
                const payload = {
                    client_id: clientId,
                    message: userMessage,
                    client_data: this.formData,
                    predictions: adjustedPreds || this.predictions || {},
                    chat_history: chatHistory
                };
                
                // Add recommendation context if in feedback discussion
                if (this.feedbackContext && this.feedbackContext.recommendation) {
                    payload.recommendation = this.feedbackContext.recommendation;
                    console.log('[LLM] Including recommendation context:', this.feedbackContext.recommendation.title);
                }
                
                console.log('[LLM] Full request payload:', JSON.stringify(payload, null, 2));
                
                const response = await fetch('http://localhost:8004/chat', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify(payload)
                });
                
                if (!response.ok) {
                    throw new Error(`Chat API error: ${response.status}`);
                }
                
                const data = await response.json();
                console.log('[LLM] Response received:', data);
                
                if (data.success && data.response) {
                    return data.response;
                } else {
                    console.warn('[LLM] No response in data, using fallback');
                    return data.response || "I'm sorry, I couldn't process your question right now. A financial advisor will review your inquiry.";
                }
                
            } catch (error) {
                console.error('[LLM] API call failed:', error);
                return "I'm sorry, I couldn't process your question right now due to a technical issue. A financial advisor will review your inquiry and respond within 24-48 hours.";
            }
        },

        toggleSessionChat(sessionId) {
            this.expandedSessionChat = this.expandedSessionChat === sessionId ? null : sessionId;
        },

        // Load session chat history from localStorage on init
        loadSessionChatHistoryFromStorage() {
            try {
                const stored = localStorage.getItem('sessionChatHistory');
                if (stored) {
                    this.sessionChatHistory = JSON.parse(stored);
                    console.log('[UI] Loaded sessionChatHistory from localStorage:', Object.keys(this.sessionChatHistory));
                    // Clean old markdown-formatted messages
                    this.cleanOldMarkdownMessages();
                }
            } catch (e) {
                console.error('[UI] Failed to load sessionChatHistory from localStorage:', e);
            }
        },

        // Clean old markdown-formatted messages from storage
        cleanOldMarkdownMessages() {
            let cleanedCount = 0;
            const markdownPattern = /\*\*.*?\*\*/;
            
            for (const sessionId in this.sessionChatHistory) {
                const messages = this.sessionChatHistory[sessionId];
                const hasMarkdown = messages.some(msg => markdownPattern.test(msg.text));
                
                if (hasMarkdown) {
                    console.log(`[UI] Found old markdown messages in session ${sessionId}, clearing...`);
                    delete this.sessionChatHistory[sessionId];
                    cleanedCount++;
                }
            }
            
            if (cleanedCount > 0) {
                console.log(`[UI] Cleared ${cleanedCount} sessions with old markdown format`);
                this.saveSessionChatHistoryToStorage();
            }
        },

        // Convert markdown to HTML (safety net for any remaining markdown)
        markdownToHtml(text) {
            if (!text) return '';
            // Replace **text** with <b>text</b>
            return text.replace(/\*\*(.*?)\*\*/g, '<b>$1</b>');
        },

        // Save session chat history to localStorage
        saveSessionChatHistoryToStorage() {
            try {
                localStorage.setItem('sessionChatHistory', JSON.stringify(this.sessionChatHistory));
            } catch (e) {
                console.error('[UI] Failed to save sessionChatHistory to localStorage:', e);
            }
        },

        // Get chat messages for a specific session (from local history or session data)
        getSessionChatMessages(sessionId) {
            console.log('[UI] getSessionChatMessages called for session:', sessionId, 'type:', typeof sessionId);
            console.log('[UI] Available sessionChatHistory keys:', Object.keys(this.sessionChatHistory));
            
            // Convert to string for consistent comparison
            const strSessionId = String(sessionId);
            let messages = [];
            
            // First check local storage
            for (const [key, storedMessages] of Object.entries(this.sessionChatHistory)) {
                if (String(key) === strSessionId) {
                    console.log('[UI] Found chat messages in sessionChatHistory:', storedMessages.length, 'messages');
                    messages = storedMessages;
                    break;
                }
            }
            
            // Then check if this is the current active session
            if (messages.length === 0 && this.dialogueSession?.id && String(this.dialogueSession.id) === strSessionId && this.chatMessages.length > 0) {
                console.log('[UI] Using current chatMessages for active session:', this.chatMessages.length, 'messages');
                messages = this.chatMessages;
            }
            
            // Convert markdown to HTML for display safety
            return messages.map(msg => ({
                ...msg,
                text: this.markdownToHtml(msg.text)
            }));
        },

        // Get the current session number to display in Dialogue tab
        getCurrentSessionNumber() {
            // First check if we have a tracked prediction session ID
            if (this.currentPredictionSessionId) {
                return this.currentPredictionSessionId;
            }
            
            // Otherwise, find the most recent session for the current client from sessionHistory
            const clientId = this.currentClientId || this.formData?.client_id;
            if (clientId && this.sessionHistory && this.sessionHistory.length > 0) {
                // Find sessions for this client, sorted by most recent
                const clientSessions = this.sessionHistory
                    .filter(s => s.client_id === clientId)
                    .sort((a, b) => new Date(b.created_at || 0) - new Date(a.created_at || 0));
                
                if (clientSessions.length > 0) {
                    return clientSessions[0].id;
                }
            }
            
            // If no session found, return null (UI will show appropriate message)
            return null;
        },

        // Save current chat messages to session history
        saveSessionChatMessages(sessionId) {
            if (this.chatMessages.length > 0 && sessionId) {
                this.sessionChatHistory[sessionId] = [...this.chatMessages];
                console.log(`[UI] Saved ${this.chatMessages.length} messages for session ${sessionId} (type: ${typeof sessionId})`);
                console.log('[UI] sessionChatHistory keys after save:', Object.keys(this.sessionChatHistory));
                // Persist to localStorage
                this.saveSessionChatHistoryToStorage();
            }
        },

        formatDate(timestamp) {
            if (!timestamp) return 'N/A';
            const date = new Date(timestamp);
            return date.toLocaleDateString() + ' ' + date.toLocaleTimeString();
        },

        showToast(message, type = 'success') {
            this.toast.message = message;
            this.toast.type = type;
            this.toast.show = true;
            setTimeout(() => { this.toast.show = false; }, 3000);
        }
    };
}
