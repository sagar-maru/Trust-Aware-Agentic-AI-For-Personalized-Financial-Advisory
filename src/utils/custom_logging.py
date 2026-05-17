"""
Logging utilities for the Trust-Aware Financial Advisor system.
"""

import sys
from pathlib import Path
from typing import Optional, Dict, Any
from loguru import logger
from .config import config


class LoggerSetup:
    """Setup and configure logging for the application."""
    
    def __init__(self):
        self.log_level = config.base_config.LOG_LEVEL
        self.log_dir = Path("logs")
        self.log_dir.mkdir(exist_ok=True)
    
    def setup_logger(self) -> None:
        """Setup the logger with appropriate configuration."""
        # Remove default logger
        logger.remove()
        
        # Console logger
        logger.add(
            sys.stdout,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
                   "<level>{level: <8}</level> | "
                   "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
                   "<level>{message}</level>",
            level=self.log_level,
            colorize=True
        )
        
        # File logger for all logs
        logger.add(
            self.log_dir / "app.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="DEBUG",
            rotation="10 MB",
            retention="30 days",
            compression="zip"
        )
        
        # File logger for errors only
        logger.add(
            self.log_dir / "error.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} | {message}",
            level="ERROR",
            rotation="5 MB",
            retention="30 days",
            compression="zip"
        )
        
        # File logger for agent decisions
        logger.add(
            self.log_dir / "agent_decisions.log",
            format="{time:YYYY-MM-DD HH:mm:ss} | {extra[agent_type]} | {extra[client_id]} | {message}",
            level="INFO",
            filter=lambda record: "agent_type" in record["extra"],
            rotation="5 MB",
            retention="60 days"
        )
    
    def get_logger(self, name: str) -> Any:
        """Get a logger instance with the given name."""
        return logger.bind(name=name)


class AgentLogger:
    """Specialized logger for agent operations."""
    
    def __init__(self, agent_type: str):
        self.agent_type = agent_type
        self.logger = logger.bind(agent_type=agent_type)
    
    def log_decision(self, client_id: str, decision: Dict[str, Any]) -> None:
        """Log an agent decision."""
        self.logger.info(
            f"Decision made for client {client_id}: {decision}",
            client_id=client_id
        )
    
    def log_reasoning_step(self, client_id: str, step: int, reasoning: str) -> None:
        """Log a reasoning step."""
        self.logger.info(
            f"Step {step}: {reasoning}",
            client_id=client_id
        )
    
    def log_prediction(self, client_id: str, predictions: Dict[str, Any]) -> None:
        """Log prediction results."""
        self.logger.info(
            f"Predictions for client {client_id}: {predictions}",
            client_id=client_id
        )
    
    def log_explanation(self, client_id: str, explanation: str) -> None:
        """Log explanation generated."""
        self.logger.info(
            f"Explanation for client {client_id}: {explanation}",
            client_id=client_id
        )
    
    def log_uncertainty(self, client_id: str, uncertainty: Dict[str, Any]) -> None:
        """Log uncertainty estimates."""
        self.logger.info(
            f"Uncertainty for client {client_id}: {uncertainty}",
            client_id=client_id
        )
    
    def log_validation(self, client_id: str, validation_result: Dict[str, Any]) -> None:
        """Log validation results."""
        self.logger.info(
            f"Validation for client {client_id}: {validation_result}",
            client_id=client_id
        )


# Setup logging on import
logger_setup = LoggerSetup()
logger_setup.setup_logger()

# Export commonly used logger
app_logger = logger_setup.get_logger("financial_advisor")
