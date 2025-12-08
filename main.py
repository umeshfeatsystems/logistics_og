import os
import io
import time
import uuid
import logging
import asyncio
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime

import uvicorn
import google.generativeai as genai
from fastapi import FastAPI, UploadFile, File, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from pypdf import PdfReader, PdfWriter

# --- PRODUCTION IMPORTS ---
from models.gemini_config import get_settings, configure_gemini, get_generation_config
from utils.helpers import setup_logging, calculate_cost, AppError

# 1. INITIALIZATION & CONFIGURATION
# ==========================================
logger = setup_logging(__name__)

try:
    settings = get_settings()
    configure_gemini()
    logger.info(f"System initialized in [{settings.ENV}] mode")
except Exception as e:
    logger.critical(f"Critical Startup Failure: {e}")
    exit(1)

# ==========================================
# 2. UTILITY FUNCTIONS (PDF Specific)
# ==========================================
def get_pdf_page_count(file_content: bytes) -> int:
    try:
        reader = PdfReader(io.BytesIO(file_content))
        return len(reader.pages)
    except Exception:
        return 0

def split_pdf(original_pdf_path: str, ranges: List[List[int]], output_dir: str, prefix: str) -> List[str]:
    try:
        reader = PdfReader(original_pdf_path)
        output_paths = []
        if not os.path.exists(output_dir): 
            os.makedirs(output_dir)
            
        for i, (start, end) in enumerate(ranges):
            writer = PdfWriter()
            if start < 1: start = 1
            if end > len(reader.pages): end = len(reader.pages)
            
            for page_num in range(start - 1, end):
                writer.add_page(reader.pages[page_num])
                
            output_filename = f"{prefix}_{i+1}_{start}-{end}.pdf"
            output_path = os.path.join(output_dir, output_filename)
            
            with open(output_path, "wb") as f:
                writer.write(f)
            output_paths.append(output_path)
        return output_paths
    except Exception as e:
        logger.error(f"PDF Split Error: {e}")
        raise AppError(f"Failed to split PDF: {str(e)}")

# ==========================================
# 3. PYDANTIC SCHEMAS
# ==========================================
class InvoiceItem(BaseModel):
    item_no: Optional[str] = None
    item_description: Optional[str] = None
    item_part_no: Optional[str] = None
    item_po_no: Optional[str] = None
    hsn_code: Optional[str] = Field(None, description="Mapped from RITC")
    quantity: Optional[float] = None
    unit: Optional[str] = None
    rate: Optional[float] = None
    amount: Optional[float] = None
    country_of_origin: Optional[str] = None
    item_cth: Optional[str] = None

class Invoice(BaseModel):
    # --- METADATA ---
    model_reasoning: str = Field(..., description="Explain logical steps used to locate Total Amount and Seller.")
    confidence_score: float = Field(..., description="Confidence score between 0.0 and 1.0")
    
    # --- DATA ---
    invoice_number: Optional[str] = None
    invoice_date: Optional[str] = None
    seller_name: Optional[str] = Field(None, description="Supplier Name")
    buyer_name: Optional[str] = None
    buyer_address: Optional[str] = None
    seller_address: Optional[str] = None
    currency: Optional[str] = None
    total_amount: Optional[float] = None
    invoice_toi: Optional[str] = Field(None, description="Terms of Invoice (IncoTerms)")
    invoice_exchange_rate: Optional[float] = None
    invoice_po_date: Optional[str] = None
    items: List[InvoiceItem] = Field(default_factory=list)

class AirwayBill(BaseModel):
    # --- METADATA ---
    model_reasoning: str = Field(..., description="Explain how MAWB and Weights were identified.")
    
    # --- DATA ---
    master_awb_no: Optional[str] = Field(None, description="The 11-digit Master Airway Bill number")
    house_awb_no: Optional[str] = Field(None, description="The House Airway Bill number (HAWB)")
    shipper_name: Optional[str] = None
    pkg_in_qty: Optional[str] = Field(None, description="Total count of pieces/packages (RCP)")
    gross_weight_kg: Optional[str] = Field(None, description="Total Gross Weight")
    chargeable_weight_kg: Optional[str] = Field(None, description="Total Chargeable Weight")
    total_freight: Optional[str] = None
    currency: Optional[str] = Field(None, description="Currency code for freight charges (e.g. USD, EUR)")
    items: List[InvoiceItem] = Field(default_factory=list, description="Summary of goods")

class DocumentClassification(BaseModel):
    invoices: List[List[int]] = Field(default_factory=list)
    airway_bills: List[List[int]] = Field(default_factory=list)
    reasoning: Optional[str] = Field(None, description="Reasoning for page splitting decisions")

class ExtractionResult(BaseModel):
    document_type: str 
    page_range: List[int]
    data: Optional[dict] = None
    error: Optional[str] = None
    token_usage: Optional[dict] = None
    cost_usd: Optional[float] = 0.0

class JobStatusResponse(BaseModel):
    job_id: str
    status: str
    created_at: datetime
    completed_at: Optional[datetime] = None
    processing_time_seconds: Optional[float] = None
    file_name: Optional[str] = None
    model_used: Optional[str] = None
    classification: Optional[DocumentClassification] = None
    results: Optional[List[ExtractionResult]] = None
    total_tokens: Optional[int] = 0
    total_cost_usd: Optional[float] = 0.0
    error: Optional[str] = None

# ==========================================
# 4. BUSINESS LOGIC & PROMPTS
# ==========================================

CLASSIFICATION_PROMPT = """
You are a Senior Document Router. Analyze this PDF structure.
### MISSION:
1. Identify the logical page ranges for **INVOICES** and **AIRWAY BILLS**.
2. **REASONING:** Briefly explain why you grouped these pages.
3. IGNORE non-essential docs like "Packing List" unless attached to invoice.

Return strictly valid page numbers in [start, end] format.
"""

INVOICE_PROMPT = """
You are a forensic Customs Data Extractor. 
### MISSION:
Extract data for Customs Filing with forensic precision.

### CRITICAL INSTRUCTION - REASONING:
Before populating the fields, analyze the document layout.
In the `model_reasoning` field, explain:
1. Where you found the **Total Amount** (e.g., "Bottom right of page 1").
2. How you identified the **Seller** vs the **Buyer**.

### FIELD MAPPING:
- **Seller Name:** Map to `seller_name`.
- **IncoTerms:** Map to `invoice_toi` (e.g. FCA, FOB).
- **Total Amount:** Map to `total_amount`.
"""

AWB_PROMPT = """
You are a Logistics Document Specialist. Extract Airway Bill details.

### MISSION:
Extract the following fields precisely. If a field is not found, leave it null.

### FIELD MAPPING:
1. **Master AWB (`master_awb_no`):** Look for the 11-digit MAWB number (top corners).
2. **House AWB (`house_awb_no`):** Look for the HAWB Number (often below MAWB).
3. **Shipper (`shipper_name`):** The name of the sender/exporter.
4. **Gross Weight (`gross_weight_kg`):** The "Actual Gross Weight" or "G.W.".
5. **Chargeable Weight (`chargeable_weight_kg`):** The "Chargeable Weight" or "Chg. Wt.".
6. **Quantity (`pkg_in_qty`):** The "No. of Pieces", "RCP", or package count.
7. **Currency (`currency`):** The 3-letter currency code (EUR, USD, etc.) associated with freight/valuation charges.

### REASONING:
In `model_reasoning`, explain explicitly which numbers you selected for MAWB vs HAWB, and where you found the Weights.
"""

async def execute_with_retry_async(func, retries=3, delay=2):
    last_err = None
    for i in range(retries):
        try:
            return await func()
        except Exception as e:
            logger.warning(f"Retry {i+1} failed: {e}")
            last_err = e
            await asyncio.sleep(delay)
    raise last_err

class PostProcessor:
    def process_invoice(self, data: Dict[str, Any]) -> Dict[str, Any]:
        toi = data.get("invoice_toi", "") or ""
        if toi and "FCA" in str(toi).upper(): data["invoice_toi"] = "FOB"
        if "items" in data and isinstance(data["items"], list):
            for item in data["items"]:
                desc = item.get("item_description", "") or ""
                part = item.get("item_part_no", "") or ""
                if part and part not in desc:
                    item["item_description"] = f"{desc} {part}".strip()
        return data

    def process_airway_bill(self, data: Dict[str, Any]) -> Dict[str, Any]:
        def clean_str(val): 
            return str(val).strip() if val else None
            
        def clean_awb(value):
            if not value: return None
            return "".join(filter(str.isalnum, str(value)))
            
        def clean_numeric_str(value):
            if not value: return None
            return "".join(c for c in str(value) if c.isdigit() or c == '.')

        if "master_awb_no" in data: data["master_awb_no"] = clean_awb(data["master_awb_no"])
        if "house_awb_no" in data: data["house_awb_no"] = clean_awb(data["house_awb_no"])
        if "gross_weight_kg" in data: data["gross_weight_kg"] = clean_numeric_str(data["gross_weight_kg"])
        if "chargeable_weight_kg" in data: data["chargeable_weight_kg"] = clean_numeric_str(data["chargeable_weight_kg"])
        
        return data

post_processor = PostProcessor()

# ==========================================
# 5. AI SERVICE FUNCTIONS
# ==========================================
async def classify_documents(pdf_path: str, model_name: str) -> DocumentClassification:
    try:
        with open(pdf_path, "rb") as f:
            total_pages = get_pdf_page_count(f.read())
    except: total_pages = 1000

    pdf_file = genai.upload_file(pdf_path, mime_type="application/pdf")
    model = genai.GenerativeModel(model_name)
    config = get_generation_config(response_schema=DocumentClassification)
    
    try:
        response = await model.generate_content_async(
            [CLASSIFICATION_PROMPT, pdf_file],
            generation_config=config,
            request_options={"timeout": 600}
        )
        raw_class = DocumentClassification.model_validate_json(response.text)
        
        def clean_ranges(ranges_list):
            cleaned = []
            for r in ranges_list:
                valid_pages = [p for p in r if isinstance(p, int) and 1 <= p <= total_pages]
                if valid_pages: cleaned.append([min(valid_pages), max(valid_pages)])
            return cleaned

        raw_class.invoices = clean_ranges(raw_class.invoices)
        raw_class.airway_bills = clean_ranges(raw_class.airway_bills)
        return raw_class
    except Exception as e:
        logger.error(f"Classification failed: {e}")
        return DocumentClassification(invoices=[[1, total_pages]], airway_bills=[])

async def extract_data(pdf_path: str, model_name: str, doc_type: str) -> Tuple[Any, Optional[dict]]:
    pdf_file = genai.upload_file(pdf_path, mime_type="application/pdf")
    model = genai.GenerativeModel(model_name)
    
    if doc_type == "invoice":
        prompt = INVOICE_PROMPT
        schema = Invoice
    else:
        prompt = AWB_PROMPT
        schema = AirwayBill
    
    config = get_generation_config(response_schema=schema)
    
    async def _call():
        return await model.generate_content_async(
            [prompt, pdf_file], 
            generation_config=config, 
            request_options={"timeout": 600}
        )
    
    try:
        response = await execute_with_retry_async(_call)
        usage = None
        if response.usage_metadata:
            usage = {
                "prompt_token_count": response.usage_metadata.prompt_token_count,
                "candidates_token_count": response.usage_metadata.candidates_token_count,
                "total_token_count": response.usage_metadata.total_token_count
            }
        return schema.model_validate_json(response.text), usage
    except Exception as e:
        logger.error(f"Extraction failed for {doc_type}: {e}")
        # --- CRITICAL FIX: Return a safe fallback with required fields ---
        fallback_data = {
            "model_reasoning": f"Extraction FAILED due to error: {str(e)}",
            "confidence_score": 0.0
        }
        # Only create the object if we can satisfy mandatory fields
        try:
            return schema(**fallback_data), None
        except:
            # Absolute worst case fallback if schema has other requirements
            # We assume schema has optional fields except for reasoning/score
            return schema.construct(**fallback_data), None

# ==========================================
# 6. FASTAPI APPLICATION
# ==========================================
app = FastAPI(title="Logistics Monolith API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS = {}
UPLOAD_DIR = "uploads"
SPLIT_DIR = "splits"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SPLIT_DIR, exist_ok=True)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    logger.error(f"Validation Error: {exc.errors()}")
    return JSONResponse(
        status_code=422,
        content={"detail": exc.errors(), "message": "Check 'file' field name."},
    )

async def run_pipeline(job_id: str, file_path: str, model_name: str):
    try:
        JOBS[job_id]["status"] = "classifying"
        start_time = time.time()
        
        logger.info(f"Job {job_id}: Classifying with {settings.CLASSIFIER_MODEL}...")
        classification = await classify_documents(file_path, settings.CLASSIFIER_MODEL)
        JOBS[job_id]["classification"] = classification.dict()
        
        JOBS[job_id]["status"] = "splitting"
        split_tasks = []
        for r in classification.invoices: split_tasks.append({"type": "invoice", "range": r})
        for r in classification.airway_bills: split_tasks.append({"type": "airway_bill", "range": r})
        
        # Fallback Logic
        ranges = [t["range"] for t in split_tasks]
        if not ranges:
             split_tasks = [{"type": "invoice", "range": [1, 1]}]
             split_paths = [file_path] 
        else:
             split_paths = split_pdf(file_path, ranges, os.path.join(SPLIT_DIR, job_id), job_id)
        
        JOBS[job_id]["status"] = "extracting"
        results = []
        total_tokens = 0
        total_cost = 0.0
        
        for i, split_path in enumerate(split_paths):
            if i >= len(split_tasks): break
            doc_type = split_tasks[i]["type"]
            page_range = split_tasks[i]["range"]
            
            pydantic_obj, usage = await extract_data(split_path, model_name, doc_type)
            extracted_data = pydantic_obj.dict()
            
            if doc_type == "invoice":
                extracted_data = post_processor.process_invoice(extracted_data)
            elif doc_type == "airway_bill":
                extracted_data = post_processor.process_airway_bill(extracted_data)
                
            if usage:
                cost = calculate_cost(model_name, usage.get("prompt_token_count", 0), usage.get("candidates_token_count", 0))
                total_tokens += usage.get("total_token_count", 0)
                total_cost += cost
            
            results.append(ExtractionResult(
                document_type=doc_type,
                page_range=page_range,
                data=extracted_data,
                token_usage=usage,
                cost_usd=total_cost
            ))
            
        JOBS[job_id]["results"] = [r.dict() for r in results]
        JOBS[job_id]["total_tokens"] = total_tokens
        JOBS[job_id]["total_cost_usd"] = total_cost
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["completed_at"] = datetime.now()
        JOBS[job_id]["processing_time_seconds"] = time.time() - start_time
        
        logger.info(f"Job {job_id} Completed in {JOBS[job_id]['processing_time_seconds']:.2f}s")
        
    except Exception as e:
        logger.error(f"Job {job_id} Failed: {e}")
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(e)

@app.post("/api/v1/process-document", response_model=JobStatusResponse)
async def process_document(file: UploadFile = File(...)):
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Only PDF allowed.")

    job_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{job_id}.pdf")
    
    try:
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
    except Exception as e:
        logger.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail="Upload failed.")
        
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "created_at": datetime.now(),
        "file_name": file.filename,
        "model_used": settings.EXTRACTOR_MODEL 
    }
    
    await run_pipeline(job_id, file_path, settings.EXTRACTOR_MODEL)
    return JobStatusResponse(**JOBS[job_id])

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, timeout_keep_alive=300)