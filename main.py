import os
import uuid
import time
import logging
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, BackgroundTasks, Form, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from models.schemas import JobSubmissionResponse, JobStatusResponse, ExtractionResult
from models.gemini_config import CONFIG
from services.classifier import classify_documents
from services.splitter import split_pdf
from services.extractor import extract_invoice, extract_airway_bill
from services.post_processing import post_processor
from services.evaluator import calculate_accuracy
from utils.helpers import setup_logging, calculate_cost

# --- Production Logging Setup ---
# Ensure we capture validation errors clearly
logger = setup_logging()

app = FastAPI(title="Logistics Document Extraction System")

# --- CORS Middleware ---
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Global State & Directories ---
JOBS = {}
UPLOAD_DIR = "uploads"
SPLIT_DIR = "splits"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SPLIT_DIR, exist_ok=True)

# --- Exception Handlers (CRITICAL FOR DEBUGGING 422) ---
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """
    Catches 422 errors and logs the exact missing field or type mismatch.
    This is essential for debugging client-side file upload issues.
    """
    error_details = exc.errors()
    logger.error(f"Validation Error on {request.url}: {error_details}")
    return JSONResponse(
        status_code=422,
        content={"detail": error_details, "message": "Input validation failed. Check if 'file' field is present in form-data."},
    )

async def process_document_task(job_id: str, file_path: str, model_name: str):
    """Background task to handle the heavy lifting of AI processing."""
    try:
        JOBS[job_id]["status"] = "classifying"
        start_time = time.time()
        
        # 1. Classify
        logger.info(f"Job {job_id}: Classifying document...")
        classification = await classify_documents(file_path, model_name=CONFIG["CLASSIFIER_MODEL"])
        JOBS[job_id]["classification"] = classification.dict()
        
        # 2. Split
        JOBS[job_id]["status"] = "splitting"
        split_tasks = []
        for r in classification.invoices:
            split_tasks.append({"type": "invoice", "range": r})
        for r in classification.airway_bills:
            split_tasks.append({"type": "airway_bill", "range": r})
            
        ranges = [t["range"] for t in split_tasks]
        if not ranges:
             # Fallback: If no ranges, treat whole file as invoice
             logger.warning(f"Job {job_id}: No classification ranges found. Fallback to full document.")
             split_tasks = [{"type": "invoice", "range": [1, 1]}] # Dummy range
             split_paths = [file_path] 
        else:
             split_paths = split_pdf(file_path, ranges, os.path.join(SPLIT_DIR, job_id), job_id)
        
        # 3. Extract
        JOBS[job_id]["status"] = "extracting"
        results = []
        total_tokens = 0
        total_cost = 0.0
        
        for i, split_path in enumerate(split_paths):
            if i >= len(split_tasks): break
            
            doc_type = split_tasks[i]["type"]
            page_range = split_tasks[i]["range"]
            
            extracted_data = None
            error = None
            usage = None
            
            try:
                if doc_type == "invoice":
                    pydantic_obj, usage = await extract_invoice(split_path, model_name)
                    extracted_data = pydantic_obj.dict()
                    # 4. Post-Process
                    extracted_data = post_processor.process_invoice(extracted_data)
                    
                elif doc_type == "airway_bill":
                    pydantic_obj, usage = await extract_airway_bill(split_path, model_name)
                    extracted_data = pydantic_obj.dict()
                
                if usage:
                    cost = calculate_cost(model_name, usage.get("prompt_token_count", 0), usage.get("candidates_token_count", 0))
                    total_tokens += usage.get("total_token_count", 0)
                    total_cost += cost
                    
            except Exception as e:
                error = str(e)
                logger.error(f"Job {job_id}: Extraction Error on part {i} - {e}")
            
            results.append(ExtractionResult(
                document_type=doc_type,
                page_range=page_range,
                data=extracted_data,
                error=error,
                token_usage=usage,
                cost_usd=total_cost
            ))
            
        JOBS[job_id]["results"] = [r.dict() for r in results]
        JOBS[job_id]["total_tokens"] = total_tokens
        JOBS[job_id]["total_cost_usd"] = total_cost
        JOBS[job_id]["status"] = "completed"
        JOBS[job_id]["completed_at"] = datetime.now()
        JOBS[job_id]["processing_time_seconds"] = time.time() - start_time
        
    except Exception as e:
        logger.error(f"Job {job_id}: Critical Failure - {e}")
        JOBS[job_id]["status"] = "failed"
        JOBS[job_id]["error"] = str(e)

@app.post("/api/v1/process-document", response_model=JobSubmissionResponse)
async def process_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """
    Accepts a PDF file for processing.
    Payload: multipart/form-data
    Field name: 'file' (MANDATORY)
    """
    # Validation: Ensure it's a PDF
    if file.content_type != "application/pdf":
        raise HTTPException(status_code=400, detail="Invalid file type. Only PDF allowed.")

    model_name = CONFIG["EXTRACTOR_MODEL"]
    job_id = str(uuid.uuid4())
    file_path = os.path.join(UPLOAD_DIR, f"{job_id}.pdf")
    
    # Non-blocking file write
    try:
        content = await file.read()
        # Use simple open() here as we already read into memory (content). 
        # For very large files (>100MB), consider streaming, but memory read is safer for now to avoid event loop blocking.
        with open(file_path, "wb") as f:
            f.write(content)
    except Exception as e:
        logger.error(f"File Upload Failed: {e}")
        raise HTTPException(status_code=500, detail="Failed to save uploaded file.")
        
    created_at = datetime.now()
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "created_at": created_at,
        "file_name": file.filename,
        "model_used": model_name
    }
    
    background_tasks.add_task(process_document_task, job_id, file_path, model_name)
    
    logger.info(f"Job submitted: {job_id}")
    return JobSubmissionResponse(job_id=job_id, status="queued", created_at=created_at)

@app.get("/api/v1/process-document/{job_id}", response_model=JobStatusResponse)
async def get_results(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Job not found")
    return JobStatusResponse(**JOBS[job_id])

if __name__ == "__main__":
    import uvicorn
    # Reload=True is useful for dev, but standard run is safer for stability
    uvicorn.run(app, host="0.0.0.0", port=8000)