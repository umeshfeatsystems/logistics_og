from typing import List, Optional, Any
from pydantic import BaseModel, Field
from datetime import datetime

# --- Nested Item Models ---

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

# --- Document Models ---

class Invoice(BaseModel):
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
    master_awb_no: Optional[str] = None
    house_awb_no: Optional[str] = None
    shipper_name: Optional[str] = None
    pkg_in_qty: Optional[str] = None
    gross_weight_kg: Optional[str] = None
    chargeable_weight_kg: Optional[str] = None
    total_freight: Optional[str] = None
    currency: Optional[str] = None
    items: List[InvoiceItem] = Field(default_factory=list, description="Summary of goods")

# --- API Response Models ---

class DocumentClassification(BaseModel):
    invoices: List[List[int]] = Field(default_factory=list)
    airway_bills: List[List[int]] = Field(default_factory=list)

class ExtractionResult(BaseModel):
    document_type: str # "invoice" or "airway_bill"
    page_range: List[int]
    data: Optional[dict] = None # Holds the Dict of Invoice or AirwayBill
    error: Optional[str] = None
    processing_time: Optional[float] = None

class JobSubmissionResponse(BaseModel):
    job_id: str
    status: str
    created_at: datetime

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
    error: Optional[str] = None