import logging
import sys
from typing import Optional, Dict, Any
from models.gemini_config import get_settings

# --- 1. Pricing Logic (PRESERVED) ---
# Pricing per 1M tokens (Estimated/Placeholder values)
PRICING = {
    # Legacy / Fallback
    "gemini-1.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-1.5-pro": {"input": 3.50, "output": 10.50},
    
    # Your Active Models
    "gemini-2.5-flash": {"input": 0.075, "output": 0.30},
    "gemini-3-pro-preview": {"input": 3.50, "output": 10.50},
    
    # Default fallback
    "default": {"input": 3.50, "output": 10.50}
}

def calculate_cost(model_name: str, input_tokens: int, output_tokens: int) -> float:
    """
    Calculates the estimated cost of a request based on token usage.
    """
    # Normalize model name to find pricing
    pricing = PRICING.get("default")
    
    # Try to find exact or partial match
    for key in PRICING:
        if key in model_name:
            pricing = PRICING[key]
            break
            
    if not pricing:
        return 0.0

    input_cost = (input_tokens / 1_000_000) * pricing["input"]
    output_cost = (output_tokens / 1_000_000) * pricing["output"]
    
    return round(input_cost + output_cost, 6)


# --- 2. Production Logging (UPGRADED) ---
def setup_logging(module_name: str = "logistics_extraction") -> logging.Logger:
    """
    Configures a production-grade logger.
    Uses settings for log levels and standardizes format.
    
    Args:
        module_name: The name of the logger (usually __name__). 
                     Defaults to 'logistics_extraction' for backward compatibility.
    """
    settings = get_settings()
    logger = logging.getLogger(module_name)

    # Prevent adding duplicate handlers if setup is called multiple times
    if logger.hasHandlers():
        return logger

    # Set Level based on Config
    # If DEBUG=True in .env, we see everything. Otherwise, only INFO+.
    log_level = logging.DEBUG if settings.DEBUG else logging.INFO
    logger.setLevel(log_level)

    # Create Console Handler
    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(log_level)

    # Specific Formatting: [Time] [Level] [Module] - Message
    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    handler.setFormatter(formatter)
    
    logger.addHandler(handler)
    
    return logger

# --- 3. Standardized Error Handling (NEW) ---
class AppError(Exception):
    """
    Base exception class for application-specific errors.
    Allows catching known business logic errors separately from crashes.
    """
    def __init__(self, message: str, code: str = "INTERNAL_ERROR", details: Optional[Dict[str, Any]] = None):
        self.message = message
        self.code = code
        self.details = details or {}
        super().__init__(self.message)