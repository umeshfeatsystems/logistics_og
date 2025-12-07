import google.generativeai as genai
from functools import lru_cache
from pydantic import BaseModel, Field, ValidationError
from pydantic_settings import BaseSettings
import sys

# --- 1. Settings Class ---
class Settings(BaseSettings):
    """
    Centralized Configuration. 
    Reads from .env file and validates types.
    """
    # System Config (Restore these fields)
    ENV: str = Field(default="development", description="Environment: development, staging, production")
    APP_NAME: str = "LogisticAI_Core"
    DEBUG: bool = Field(default=False, description="Enable debug logging")

    # Required Credentials
    GEMINI_API_KEY: str = Field(..., description="Google Gemini API Key")

    # Model Configuration
    # Classification uses FLASH for speed (Routing)
    CLASSIFIER_MODEL: str = "gemini-2.5-flash" 
    
    # Extraction uses PRO for reasoning (Complex Data)
    EXTRACTOR_MODEL: str = "gemini-3-pro-preview" 
    
    # Generation Defaults
    DEFAULT_TEMPERATURE: float = 0.0

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"

@lru_cache()
def get_settings() -> Settings:
    try:
        return Settings()
    except ValidationError as e:
        print("CRITICAL: Configuration Validation Failed!")
        print(e.json())
        sys.exit(1)

# --- 2. SDK Initialization ---
def configure_gemini():
    settings = get_settings()
    genai.configure(api_key=settings.GEMINI_API_KEY)

# --- 3. Schema Utilities (Centralized Here) ---
def resolve_refs(schema, defs=None):
    if defs is None:
        defs = schema.get("$defs", {}) or schema.get("definitions", {})
    
    if isinstance(schema, dict):
        if "$ref" in schema:
            ref = schema["$ref"]
            name = ref.split("/")[-1]
            if name in defs:
                return resolve_refs(defs[name], defs)
        new_schema = {}
        for k, v in schema.items():
            if k in ["$defs", "definitions"]: continue
            new_schema[k] = resolve_refs(v, defs)
        return new_schema
    elif isinstance(schema, list):
        return [resolve_refs(item, defs) for item in schema]
    return schema

def clean_schema(schema):
    """
    Cleans Pydantic JSON schema for Gemini compatibility.
    """
    schema = resolve_refs(schema)
    
    def _clean(s):
        if isinstance(s, dict):
            # Handle Optional fields (anyOf: [type, null])
            if "anyOf" in s:
                for opt in s["anyOf"]:
                    if opt.get("type") != "null":
                        return _clean(opt)
            
            # Remove forbidden keys
            for key in ["default", "title", "$defs", "definitions"]:
                if key in s:
                    del s[key]
            
            # Recurse
            for key, value in s.items():
                s[key] = _clean(value)
        
        elif isinstance(s, list):
            for i, item in enumerate(s):
                s[i] = _clean(item)
        return s

    return _clean(schema)

def get_generation_config(response_schema=None):
    settings = get_settings()
    
    config = {
        "response_mime_type": "application/json",
        "temperature": settings.DEFAULT_TEMPERATURE,
    }
    
    if response_schema:
        try:
            if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
                raw_schema = response_schema.model_json_schema()
                config["response_schema"] = clean_schema(raw_schema)
            else:
                config["response_schema"] = response_schema
        except Exception as e:
            print(f"Schema cleaning failed: {e}")
            config["response_schema"] = response_schema
            
    return config