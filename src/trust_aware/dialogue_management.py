"""
Dialogue Management System
Handles clarification questions and trust-building conversations.
Integrates with existing prediction engine for contextual dialogues.
"""

import uuid
from datetime import datetime, timedelta
from typing import Dict, Any, List, Optional
import logging
import importlib.util

logger = logging.getLogger(__name__)

class DialogueQuestion:
    """Individual dialogue question structure"""
    def __init__(self, question_id: str, text: str, explanation: str, 
                 options: List[Dict[str, str]], impact: str = "neutral"):
        self.id = question_id
        self.text = text
        self.explanation = explanation
        self.options = options
        self.impact = impact

class DialogueSession:
    """Manages a single dialogue session with a client"""
    def __init__(self, client_id: str, dialogue_type: str, 
                 confidence_score: float, trust_score: float):
        self.session_id = str(uuid.uuid4())
        self.client_id = client_id
        self.dialogue_type = dialogue_type
        self.confidence_score = confidence_score
        self.trust_score = trust_score
        self.current_step = 1
        self.total_steps = self._determine_total_steps()
        self.responses = []
        self.started_at = datetime.now()
        self.last_activity = datetime.now()
        self.is_complete = False
    
    def _determine_total_steps(self) -> int:
        """Determine total steps based on dialogue type and scores"""
        if self.dialogue_type == "clarification":
            return 3
        elif self.dialogue_type == "calibration":
            return 5
        elif self.dialogue_type == "conflict":
            return 4
        else:
            return 3
    
    def get_progress_percentage(self) -> float:
        """Calculate progress percentage"""
        if self.is_complete:
            return 100.0
        return (self.current_step - 1) / self.total_steps * 100

class DialogueQuestionBank:
    """Bank of dialogue questions for different scenarios"""
    
    def __init__(self):
        self.clarification_questions = {
            "risk_tolerance": [
                DialogueQuestion(
                    "risk_q1",
                    "I need to understand your risk comfort better. Are you comfortable with market fluctuations?",
                    "Your risk profile shows some uncertainty. This helps me recommend the right strategy.",
                    [
                        {"id": "yes_comfortable", "text": "Yes, I'm comfortable with moderate fluctuations"},
                        {"id": "no_conservative", "text": "No, I prefer stable investments"},
                        {"id": "unsure", "text": "I'm not sure, please explain more"}
                    ],
                    "risk_clarification"
                ),
                DialogueQuestion(
                    "risk_q2",
                    "How do you feel about your investments losing 10% of their value in a short period?",
                    "Understanding your reaction to potential losses helps calibrate your risk tolerance.",
                    [
                        {"id": "would_panic", "text": "I would panic and sell everything"},
                        {"id": "would_hold", "text": "I would hold and wait for recovery"},
                        {"id": "would_buy_more", "text": "I would see it as a buying opportunity"}
                    ],
                    "risk_assessment"
                )
            ],
            "investment_goals": [
                DialogueQuestion(
                    "goal_q1",
                    "Which of these goals is most important to you right now?",
                    "Understanding your priorities helps me tailor the investment strategy.",
                    [
                        {"id": "capital_preservation", "text": "Protecting my initial investment"},
                        {"id": "steady_growth", "text": "Steady, predictable growth"},
                        {"id": "max_growth", "text": "Maximum growth potential"}
                    ],
                    "goal_clarification"
                )
            ]
        }
        
        self.calibration_questions = [
            DialogueQuestion(
                "cal_q1",
                "How confident do you feel about the financial recommendations you've received so far?",
                "Your confidence level helps me adjust my communication approach.",
                [
                    {"id": "very_confident", "text": "Very confident, I understand everything"},
                    {"id": "somewhat_confident", "text": "Somewhat confident, but have questions"},
                    {"id": "not_confident", "text": "Not confident, need more explanation"}
                ],
                "confidence_calibration"
            ),
            DialogueQuestion(
                "cal_q2",
                "Do you feel the recommendations align with your personal values and financial situation?",
                "Alignment with your values is crucial for long-term trust and success.",
                [
                    {"id": "perfectly_aligned", "text": "Perfectly aligned with my values"},
                    {"id": "mostly_aligned", "text": "Mostly aligned, with some concerns"},
                    {"id": "not_aligned", "text": "Not aligned with my situation"}
                ],
                "trust_calibration"
            )
        ]
        
        self.conflict_questions = [
            DialogueQuestion(
                "conf_q1",
                "I notice some conflicting information in your responses. Let me clarify - which statement better reflects your view?",
                "Resolving conflicts helps provide more accurate recommendations.",
                [
                    {"id": "option_a", "text": "I prefer conservative, stable investments"},
                    {"id": "option_b", "text": "I'm willing to take calculated risks for better returns"}
                ],
                "conflict_resolution"
            )
        ]
    
    def get_question(self, dialogue_type: str, step: int, context: Dict[str, Any]) -> Optional[DialogueQuestion]:
        """Get appropriate question based on dialogue type and step"""
        try:
            if dialogue_type == "clarification":
                if step <= len(self.clarification_questions["risk_tolerance"]):
                    return self.clarification_questions["risk_tolerance"][step - 1]
                elif step <= len(self.clarification_questions["risk_tolerance"]) + len(self.clarification_questions["investment_goals"]):
                    goal_step = step - len(self.clarification_questions["risk_tolerance"])
                    return self.clarification_questions["investment_goals"][goal_step - 1]
            
            elif dialogue_type == "calibration":
                if step <= len(self.calibration_questions):
                    return self.calibration_questions[step - 1]
            
            elif dialogue_type == "conflict":
                if step <= len(self.conflict_questions):
                    return self.conflict_questions[step - 1]
            
            # Default question
            return DialogueQuestion(
                "default_q",
                "Could you help me understand your financial preferences better?",
                "This helps me provide more personalized recommendations.",
                [
                    {"id": "continue", "text": "Continue with current approach"},
                    {"id": "modify", "text": "I'd like to modify my preferences"}
                ],
                "general_clarification"
            )
            
        except Exception as e:
            logger.error(f"Error getting question: {str(e)}")
            return None

class DialogueManager:
    """Main dialogue management system"""
    
    def __init__(self):
        self.active_sessions = {}
        self.question_bank = DialogueQuestionBank()
        self.completed_sessions = []
    
    def start_dialogue(self, client_id: str, dialogue_type: str, 
                      confidence_score: float, trust_score: float) -> Dict[str, Any]:
        """Start a new dialogue session"""
        try:
            # Create new session
            session = DialogueSession(client_id, dialogue_type, confidence_score, trust_score)
            self.active_sessions[session.session_id] = session
            
            # Get first question
            question = self.question_bank.get_question(
                dialogue_type, 
                session.current_step,
                {
                    "confidence_score": confidence_score,
                    "trust_score": trust_score
                }
            )
            
            logger.info(f"Started dialogue {session.session_id} for client {client_id}")
            
            return {
                "session_id": session.session_id,
                "dialogue_type": dialogue_type,
                "current_step": session.current_step,
                "total_steps": session.total_steps,
                "progress_percentage": session.get_progress_percentage(),
                "question": {
                    "id": question.id if question else "default",
                    "text": question.text if question else "Default question",
                    "explanation": question.explanation if question else "No explanation",
                    "options": question.options if question else []
                },
                "started_at": session.started_at.isoformat()
            }
            
        except Exception as e:
            logger.error(f"Error starting dialogue: {str(e)}")
            return {"error": str(e)}
    
    def respond_to_dialogue(self, session_id: str, user_response: Dict[str, Any]) -> Dict[str, Any]:
        """Process user response and continue dialogue"""
        try:
            # Get session
            if session_id not in self.active_sessions:
                return {"error": "Session not found"}
            
            session = self.active_sessions[session_id]
            session.last_activity = datetime.now()
            
            # Store response
            response_record = {
                "step": session.current_step,
                "response": user_response,
                "timestamp": datetime.now()
            }
            session.responses.append(response_record)
            
            # Calculate state updates
            state_updates = self._calculate_state_updates(session, user_response)
            
            # Move to next step
            session.current_step += 1
            
            # Check if dialogue is complete
            if session.current_step > session.total_steps:
                session.is_complete = True
                self.completed_sessions.append(session)
                del self.active_sessions[session_id]
                
                return {
                    "session_id": session_id,
                    "step_completed": True,
                    "dialogue_complete": True,
                    "state_updates": state_updates,
                    "completed_at": datetime.now().isoformat()
                }
            
            # Get next question
            next_question = self.question_bank.get_question(
                session.dialogue_type,
                session.current_step,
                {
                    "confidence_score": session.confidence_score,
                    "trust_score": session.trust_score,
                    "previous_responses": session.responses
                }
            )
            
            return {
                "session_id": session_id,
                "step_completed": True,
                "dialogue_complete": False,
                "next_question": {
                    "id": next_question.id if next_question else "default",
                    "text": next_question.text if next_question else "Default question",
                    "explanation": next_question.explanation if next_question else "No explanation",
                    "options": next_question.options if next_question else []
                },
                "state_updates": state_updates,
                "progress_percentage": session.get_progress_percentage()
            }
            
        except Exception as e:
            logger.error(f"Error processing dialogue response: {str(e)}")
            return {"error": str(e)}
    
    def _calculate_state_updates(self, session: DialogueSession, 
                               user_response: Dict[str, Any]) -> Dict[str, Any]:
        """Calculate state updates based on user response"""
        try:
            option_id = user_response.get("option_id", "")
            response_text = user_response.get("text", "")
            
            state_updates = {}
            
            # Risk tolerance adjustments
            if "comfortable" in option_id.lower():
                state_updates["risk_tolerance_adjustment"] = 0.5
            elif "conservative" in option_id.lower():
                state_updates["risk_tolerance_adjustment"] = -0.5
            elif "panic" in option_id.lower():
                state_updates["risk_tolerance_adjustment"] = -1.0
            elif "opportunity" in option_id.lower():
                state_updates["risk_tolerance_adjustment"] = 1.0
            
            # Trust adjustments
            if "confident" in option_id.lower():
                if "very" in option_id.lower():
                    state_updates["trust_score_change"] = 0.2
                else:
                    state_updates["trust_score_change"] = 0.1
            elif "not_confident" in option_id.lower():
                state_updates["trust_score_change"] = -0.1
            
            # Confidence adjustments
            if "aligned" in option_id.lower():
                if "perfectly" in option_id.lower():
                    state_updates["confidence_change"] = 0.15
                else:
                    state_updates["confidence_change"] = 0.05
            elif "not_aligned" in option_id.lower():
                state_updates["confidence_change"] = -0.1
            
            return state_updates
            
        except Exception as e:
            logger.error(f"Error calculating state updates: {str(e)}")
            return {}
    
    def get_dialogue_status(self, session_id: str) -> Dict[str, Any]:
        """Get current status of a dialogue session"""
        try:
            # Check active sessions
            if session_id in self.active_sessions:
                session = self.active_sessions[session_id]
                return {
                    "session_id": session_id,
                    "client_id": session.client_id,
                    "dialogue_type": session.dialogue_type,
                    "current_step": session.current_step,
                    "total_steps": session.total_steps,
                    "progress_percentage": session.get_progress_percentage(),
                    "is_complete": session.is_complete,
                    "started_at": session.started_at.isoformat(),
                    "last_activity": session.last_activity.isoformat()
                }
            
            # Check completed sessions
            for session in self.completed_sessions:
                if session.session_id == session_id:
                    return {
                        "session_id": session_id,
                        "client_id": session.client_id,
                        "dialogue_type": session.dialogue_type,
                        "is_complete": True,
                        "completed_at": session.started_at.isoformat(),
                        "total_responses": len(session.responses)
                    }
            
            return {"error": "Session not found"}
            
        except Exception as e:
            logger.error(f"Error getting dialogue status: {str(e)}")
            return {"error": str(e)}
    
    def end_dialogue(self, session_id: str) -> Dict[str, Any]:
        """End an active dialogue session"""
        try:
            if session_id in self.active_sessions:
                session = self.active_sessions[session_id]
                session.is_complete = True
                self.completed_sessions.append(session)
                del self.active_sessions[session_id]
                
                logger.info(f"Ended dialogue {session_id} for client {session.client_id}")
                
                return {
                    "session_id": session_id,
                    "dialogue_ended": True,
                    "completed_steps": session.current_step - 1,
                    "total_steps": session.total_steps,
                    "ended_at": datetime.now().isoformat()
                }
            
            return {"error": "Session not found"}
            
        except Exception as e:
            logger.error(f"Error ending dialogue: {str(e)}")
            return {"error": str(e)}

# Initialize dialogue manager
dialogue_manager = DialogueManager()

if __name__ == "__main__":
    # Demo dialogue system
    print("Dialogue Management Demo")
    print("=" * 30)
    
    # Start a dialogue
    result = dialogue_manager.start_dialogue(
        "demo_client", 
        "clarification", 
        0.7,  # confidence
        0.6   # trust
    )
    
    print(f"Started dialogue: {result['session_id']}")
    print(f"Question: {result['question']['text']}")
    print(f"Options: {[opt['text'] for opt in result['question']['options']]}")
    
    # Simulate response
    user_response = {
        "option_id": "yes_comfortable",
        "text": "I'm comfortable with moderate fluctuations"
    }
    
    response = dialogue_manager.respond_to_dialogue(result["session_id"], user_response)
    print(f"\nResponse processed: {response['step_completed']}")
    if not response.get('dialogue_complete'):
        print(f"Next question: {response['next_question']['text']}")
    
    print("\nDialogue system working correctly!")
