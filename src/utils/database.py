"""
SQLite Database Module for Trust-Aware Financial Advisor
Handles persistent storage of feedback, sessions, and learning data.
"""

import sqlite3
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, List, Optional

logger = logging.getLogger(__name__)

# Database path - stored in project root
db_path = Path(__file__).parent.parent.parent / "data" / "trust_aware.db"

def get_db_connection() -> sqlite3.Connection:
    """Get database connection with row factory"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    return conn

def init_database():
    """Initialize database with all required tables"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Feedback table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            client_id TEXT NOT NULL,
            recommendation_id TEXT,
            feedback_type TEXT,
            rating INTEGER,
            comments TEXT,
            suggested_changes TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            processed BOOLEAN DEFAULT 0
        )
    """)
    
    # User sessions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS user_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            client_id TEXT NOT NULL,
            session_data TEXT,
            predictions TEXT,
            recommendations TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(client_id, timestamp)
        )
    """)
    
    # Learning patterns table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS learning_patterns (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            client_id TEXT NOT NULL,
            pattern_type TEXT,
            attribute_name TEXT,
            original_value REAL,
            adjusted_value REAL,
            adjustment_reason TEXT,
            confidence REAL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            active BOOLEAN DEFAULT 1
        )
    """)
    
    # Profile history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS profile_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            client_id TEXT NOT NULL,
            profile_snapshot TEXT,
            change_summary TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Create indexes for performance
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_feedback_client ON feedback(client_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_client ON user_sessions(client_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_patterns_client ON learning_patterns(client_id)")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_profile_client ON profile_history(client_id)")
    
    conn.commit()
    conn.close()
    logger.info("Database initialized successfully")

# ============================================================================
# FEEDBACK OPERATIONS
# ============================================================================

def store_feedback(
    client_id: str,
    recommendation_id: str,
    feedback_type: str,
    rating: Optional[int] = None,
    comments: Optional[str] = None,
    suggested_changes: Optional[List[str]] = None
) -> int:
    """Store user feedback and return feedback ID"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO feedback 
            (client_id, recommendation_id, feedback_type, rating, comments, suggested_changes)
            VALUES (?, ?, ?, ?, ?, ?)
        """, (
            client_id,
            recommendation_id,
            feedback_type,
            rating,
            comments,
            json.dumps(suggested_changes) if suggested_changes else None
        ))
        
        feedback_id = cursor.lastrowid
        conn.commit()
        logger.info(f"Feedback stored: ID={feedback_id}, client={client_id}, type={feedback_type}")
        return feedback_id
        
    except Exception as e:
        logger.error(f"Error storing feedback: {str(e)}")
        conn.rollback()
        raise
    finally:
        conn.close()

def get_feedback_for_client(client_id: str, limit: int = 50) -> List[Dict[str, Any]]:
    """Get feedback history for a client"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT * FROM feedback 
            WHERE client_id = ? 
            ORDER BY timestamp DESC 
            LIMIT ?
        """, (client_id, limit))
        
        rows = cursor.fetchall()
        feedback_list = []
        
        for row in rows:
            feedback = dict(row)
            if feedback.get('suggested_changes'):
                feedback['suggested_changes'] = json.loads(feedback['suggested_changes'])
            feedback_list.append(feedback)
            
        return feedback_list
        
    except Exception as e:
        logger.error(f"Error retrieving feedback: {str(e)}")
        return []
    finally:
        conn.close()

def get_unprocessed_feedback() -> List[Dict[str, Any]]:
    """Get all unprocessed feedback for learning system"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT * FROM feedback 
            WHERE processed = 0 
            ORDER BY timestamp ASC
        """)
        
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
        
    except Exception as e:
        logger.error(f"Error retrieving unprocessed feedback: {str(e)}")
        return []
    finally:
        conn.close()

def mark_feedback_processed(feedback_id: int):
    """Mark feedback as processed"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            UPDATE feedback SET processed = 1 
            WHERE id = ?
        """, (feedback_id,))
        conn.commit()
        
    except Exception as e:
        logger.error(f"Error marking feedback processed: {str(e)}")
        conn.rollback()
    finally:
        conn.close()

# ============================================================================
# SESSION OPERATIONS
# ============================================================================

def store_session(
    client_id: str,
    session_data: Dict[str, Any],
    predictions: Dict[str, Any],
    recommendations: List[Dict[str, Any]]
) -> int:
    """Store user session data"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO user_sessions 
            (client_id, session_data, predictions, recommendations)
            VALUES (?, ?, ?, ?)
        """, (
            client_id,
            json.dumps(session_data),
            json.dumps(predictions),
            json.dumps(recommendations)
        ))
        
        session_id = cursor.lastrowid
        conn.commit()
        logger.info(f"Session stored: ID={session_id}, client={client_id}")
        return session_id
        
    except Exception as e:
        logger.error(f"Error storing session: {str(e)}")
        conn.rollback()
        raise
    finally:
        conn.close()

def get_client_sessions(client_id: str, limit: int = 10) -> List[Dict[str, Any]]:
    """Get session history for a client"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT * FROM user_sessions 
            WHERE client_id = ? 
            ORDER BY timestamp DESC 
            LIMIT ?
        """, (client_id, limit))
        
        rows = cursor.fetchall()
        sessions = []
        
        for row in rows:
            session = dict(row)
            session['session_data'] = json.loads(session.get('session_data', '{}'))
            session['predictions'] = json.loads(session.get('predictions', '{}'))
            session['recommendations'] = json.loads(session.get('recommendations', '[]'))
            sessions.append(session)
            
        return sessions
        
    except Exception as e:
        logger.error(f"Error retrieving sessions: {str(e)}")
        return []
    finally:
        conn.close()

# ============================================================================
# LEARNING PATTERNS OPERATIONS
# ============================================================================

def store_learning_pattern(
    client_id: str,
    pattern_type: str,
    attribute_name: str,
    original_value: float,
    adjusted_value: float,
    adjustment_reason: str,
    confidence: float
) -> int:
    """Store a learning pattern/adaptation"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO learning_patterns 
            (client_id, pattern_type, attribute_name, original_value, 
             adjusted_value, adjustment_reason, confidence)
            VALUES (?, ?, ?, ?, ?, ?, ?)
        """, (
            client_id, pattern_type, attribute_name, original_value,
            adjusted_value, adjustment_reason, confidence
        ))
        
        pattern_id = cursor.lastrowid
        conn.commit()
        logger.info(f"Learning pattern stored: ID={pattern_id}, client={client_id}, attribute={attribute_name}")
        return pattern_id
        
    except Exception as e:
        logger.error(f"Error storing learning pattern: {str(e)}")
        conn.rollback()
        raise
    finally:
        conn.close()

def get_active_patterns(client_id: str) -> List[Dict[str, Any]]:
    """Get active learning patterns for a client"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT * FROM learning_patterns 
            WHERE client_id = ? AND active = 1
            ORDER BY timestamp DESC
        """, (client_id,))
        
        rows = cursor.fetchall()
        return [dict(row) for row in rows]
        
    except Exception as e:
        logger.error(f"Error retrieving patterns: {str(e)}")
        return []
    finally:
        conn.close()

def get_learning_stats(client_id: str) -> Dict[str, Any]:
    """Get learning statistics for a client"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        # Total feedback count
        cursor.execute("""
            SELECT COUNT(*) as total, 
                   SUM(CASE WHEN processed = 1 THEN 1 ELSE 0 END) as processed,
                   AVG(rating) as avg_rating
            FROM feedback 
            WHERE client_id = ?
        """, (client_id,))
        
        feedback_stats = dict(cursor.fetchone())
        
        # Total patterns
        cursor.execute("""
            SELECT COUNT(*) as total_patterns,
                   AVG(ABS(adjusted_value - original_value)) as avg_adjustment
            FROM learning_patterns 
            WHERE client_id = ? AND active = 1
        """, (client_id,))
        
        pattern_stats = dict(cursor.fetchone())
        
        # Session count
        cursor.execute("""
            SELECT COUNT(*) as session_count
            FROM user_sessions 
            WHERE client_id = ?
        """, (client_id,))
        
        session_stats = dict(cursor.fetchone())
        
        return {
            "feedback": feedback_stats,
            "patterns": pattern_stats,
            "sessions": session_stats
        }
        
    except Exception as e:
        logger.error(f"Error retrieving learning stats: {str(e)}")
        return {}
    finally:
        conn.close()

# ============================================================================
# PROFILE HISTORY OPERATIONS
# ============================================================================

def store_profile_history(
    client_id: str,
    profile_snapshot: Dict[str, Any],
    change_summary: str
) -> int:
    """Store profile snapshot for evolution tracking"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO profile_history 
            (client_id, profile_snapshot, change_summary)
            VALUES (?, ?, ?)
        """, (
            client_id,
            json.dumps(profile_snapshot),
            change_summary
        ))
        
        history_id = cursor.lastrowid
        conn.commit()
        logger.info(f"Profile history stored: ID={history_id}, client={client_id}")
        return history_id
        
    except Exception as e:
        logger.error(f"Error storing profile history: {str(e)}")
        conn.rollback()
        raise
    finally:
        conn.close()

def get_profile_evolution(client_id: str, limit: int = 20) -> List[Dict[str, Any]]:
    """Get profile evolution history"""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            SELECT * FROM profile_history 
            WHERE client_id = ? 
            ORDER BY timestamp ASC 
            LIMIT ?
        """, (client_id, limit))
        
        rows = cursor.fetchall()
        history = []
        
        for row in rows:
            entry = dict(row)
            entry['profile_snapshot'] = json.loads(entry.get('profile_snapshot', '{}'))
            history.append(entry)
            
        return history
        
    except Exception as e:
        logger.error(f"Error retrieving profile evolution: {str(e)}")
        return []
    finally:
        conn.close()

# ============================================================================
# DATABASE MANAGEMENT
# ============================================================================

def clear_database() -> Dict[str, int]:
    """Clear all data from database tables. Use with caution - for DEV_MODE only."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    deleted_counts = {}
    
    try:
        # Get counts before deletion for reporting
        tables = ['feedback', 'user_sessions', 'learning_patterns', 'profile_history']
        
        for table in tables:
            cursor.execute(f"SELECT COUNT(*) FROM {table}")
            count = cursor.fetchone()[0]
            deleted_counts[table] = count
            
            # Delete all records
            cursor.execute(f"DELETE FROM {table}")
            logger.info(f"Cleared {count} records from {table}")
            
            # Reset auto-increment counter for SQLite
            # First check if sqlite_sequence table exists
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='sqlite_sequence'")
            if cursor.fetchone():
                # Reset the sequence to 0 so next insert starts at 1
                cursor.execute(f"DELETE FROM sqlite_sequence WHERE name='{table}'")
                cursor.execute(f"INSERT INTO sqlite_sequence (name, seq) VALUES ('{table}', 0)")
                logger.info(f"Reset sequence for {table} to 0")
            else:
                # If sqlite_sequence doesn't exist, create it
                logger.info(f"sqlite_sequence table not found, creating it")
                cursor.execute("CREATE TABLE IF NOT EXISTS sqlite_sequence (name TEXT PRIMARY KEY, seq INTEGER)")
                cursor.execute(f"INSERT INTO sqlite_sequence (name, seq) VALUES ('{table}', 0)")
        
        # Also reset dialogue_sessions table if it exists
        try:
            cursor.execute("SELECT COUNT(*) FROM dialogue_sessions")
            count = cursor.fetchone()[0]
            if count > 0:
                cursor.execute("DELETE FROM dialogue_sessions")
                deleted_counts['dialogue_sessions'] = count
                logger.info(f"Cleared {count} records from dialogue_sessions")
                cursor.execute("DELETE FROM sqlite_sequence WHERE name='dialogue_sessions'")
                cursor.execute("INSERT OR REPLACE INTO sqlite_sequence (name, seq) VALUES ('dialogue_sessions', 0)")
        except:
            pass  # Table might not exist
        
        conn.commit()
        
        # VACUUM to reclaim space and potentially reset sequences
        try:
            cursor.execute("VACUUM")
            logger.info("Database vacuumed successfully")
        except:
            pass
        
        logger.warning("DATABASE CLEARED - All learning data deleted and sequences reset")
        
        return {
            "status": "success",
            "message": "Database cleared successfully",
            "deleted_records": deleted_counts,
            "total_deleted": sum(deleted_counts.values())
        }
        
    except Exception as e:
        logger.error(f"Error clearing database: {str(e)}")
        conn.rollback()
        return {
            "status": "error",
            "message": str(e),
            "deleted_records": {}
        }
    finally:
        conn.close()

# ============================================================================
# INITIALIZATION
# ============================================================================

# Auto-initialize on import
init_database()
