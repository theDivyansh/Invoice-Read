"""
Pydantic Schemas for API Request/Response Validation
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime


# ===== COMPANY SCHEMA =====
class CompanySchema(BaseModel):
    company_name: Optional[str] = None
    company_address: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[datetime] = None


# ===== CUSTOMER SCHEMA =====
class CustomerSchema(BaseModel):
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    customer_address: Optional[str] = None
    date_of_product_received: Optional[datetime] = None


# ===== AMOUNT SCHEMA (Indian Tax System) =====
class AmountSchema(BaseModel):
    subtotal_amount: Optional[float] = None
    sgst_amount: Optional[float] = None
    sgst_percentage: Optional[float] = None
    cgst_amount: Optional[float] = None
    cgst_percentage: Optional[float] = None
    igst_amount: Optional[float] = None
    igst_percentage: Optional[float] = None
    discount_amount: Optional[float] = None
    total_amount_to_be_paid: Optional[float] = None
    currency: str = "INR"


# ===== LINE ITEM =====
class LineItemSchema(BaseModel):
    item_description: Optional[str] = None
    quantity: Optional[float] = None
    unit_price: Optional[float] = None
    amount: Optional[float] = None
    tax_percentage: Optional[float] = None

    class Config:
        from_attributes = True


# ===== DOCUMENT SCHEMAS =====
class DocumentResponse(BaseModel):
    id: int
    filename: str
    original_filename: str
    file_type: str
    file_size: int
    upload_date: datetime
    status: str
    error_message: Optional[str] = None

    class Config:
        from_attributes = True


class FileUploadResponse(BaseModel):
    id: int
    filename: str
    original_filename: str
    message: str


# ===== INVOICE SCHEMAS =====
class InvoiceBase(BaseModel):
    # COMPANY SCHEMA
    company_name: Optional[str] = None
    company_address: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[datetime] = None

    # CUSTOMER SCHEMA
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    customer_address: Optional[str] = None
    date_of_product_received: Optional[datetime] = None

    # AMOUNT SCHEMA (Indian Tax System)
    subtotal_amount: Optional[float] = None
    sgst_amount: Optional[float] = None
    sgst_percentage: Optional[float] = None
    cgst_amount: Optional[float] = None
    cgst_percentage: Optional[float] = None
    igst_amount: Optional[float] = None
    igst_percentage: Optional[float] = None
    discount_amount: Optional[float] = None
    total_amount_to_be_paid: Optional[float] = None
    currency: str = "INR"

    # Metadata
    raw_text: Optional[str] = None
    confidence_score: Optional[float] = None
    is_validated: bool = False


class InvoiceCreate(InvoiceBase):
    document_id: int
    line_items: List[LineItemSchema] = []


class InvoiceUpdate(InvoiceBase):
    company_name: Optional[str] = None
    company_address: Optional[str] = None
    invoice_number: Optional[str] = None
    invoice_date: Optional[datetime] = None
    customer_name: Optional[str] = None
    customer_phone: Optional[str] = None
    customer_address: Optional[str] = None
    date_of_product_received: Optional[datetime] = None
    subtotal_amount: Optional[float] = None
    sgst_amount: Optional[float] = None
    sgst_percentage: Optional[float] = None
    cgst_amount: Optional[float] = None
    cgst_percentage: Optional[float] = None
    igst_amount: Optional[float] = None
    igst_percentage: Optional[float] = None
    discount_amount: Optional[float] = None
    total_amount_to_be_paid: Optional[float] = None
    currency: Optional[str] = None
    is_validated: Optional[bool] = None


class InvoiceResponse(InvoiceBase):
    id: int
    document_id: int
    extraction_date: datetime
    created_at: datetime
    updated_at: datetime
    line_items: List[LineItemSchema] = []

    class Config:
        from_attributes = True


# ===== PROCESSING RESPONSE =====
class ProcessedDocumentResponse(BaseModel):
    document_id: int
    invoice_id: Optional[int] = None
    status: str
    message: str
    extracted_data: Optional[InvoiceResponse] = None


# ===== BATCH PROCESSING =====
class BatchProcessResponse(BaseModel):
    total_documents: int
    processed: int
    failed: int
    results: List[ProcessedDocumentResponse]


# ===== STATISTICS =====
class StatisticsResponse(BaseModel):
    total_documents: int
    total_invoices: int
    success_rate: float
    average_confidence: float
    documents_by_status: Dict[str, int]
