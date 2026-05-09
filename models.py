from sqlalchemy import Column, Integer, String, DateTime, Text, Float, JSON, Boolean, Enum
from sqlalchemy.ext.declarative import declarative_base
from datetime import datetime
import enum

Base = declarative_base()


class ProcessingStatusEnum(str, enum.Enum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class Document(Base):
    """Document model for storing uploaded documents"""
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(255), nullable=False)
    original_filename = Column(String(255), nullable=False)
    file_path = Column(String(500), nullable=False)
    file_type = Column(String(50), nullable=False)  # pdf, image, etc.
    file_size = Column(Integer)
    upload_date = Column(DateTime, default=datetime.utcnow, nullable=False)
    status = Column(Enum(ProcessingStatusEnum), default=ProcessingStatusEnum.PENDING)
    error_message = Column(Text, nullable=True)


class Invoice(Base):
    """Invoice model for storing extracted invoice data"""
    __tablename__ = "invoices"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, nullable=False, index=True)
    
    # ===== COMPANY SCHEMA =====
    company_name = Column(String(255), nullable=True)
    company_address = Column(Text, nullable=True)
    invoice_number = Column(String(100), nullable=True, index=True)
    invoice_date = Column(DateTime, nullable=True)
    
    # ===== CUSTOMER SCHEMA =====
    customer_name = Column(String(255), nullable=True)
    customer_phone = Column(String(20), nullable=True)
    customer_address = Column(Text, nullable=True)
    date_of_product_received = Column(DateTime, nullable=True)
    
    # ===== AMOUNT SCHEMA (Indian Tax System) =====
    subtotal_amount = Column(Float, nullable=True)
    sgst_amount = Column(Float, nullable=True)  # State Goods and Services Tax
    sgst_percentage = Column(Float, nullable=True)
    cgst_amount = Column(Float, nullable=True)  # Central Goods and Services Tax
    cgst_percentage = Column(Float, nullable=True)
    igst_amount = Column(Float, nullable=True)  # Integrated Goods and Services Tax
    igst_percentage = Column(Float, nullable=True)
    discount_amount = Column(Float, nullable=True)
    total_amount_to_be_paid = Column(Float, nullable=True)
    
    currency = Column(String(10), default="INR")
    
    # Legacy fields for backward compatibility
    vendor_name = Column(String(255), nullable=True)
    vendor_address = Column(Text, nullable=True)
    vendor_phone = Column(String(20), nullable=True)
    vendor_email = Column(String(100), nullable=True)
    due_date = Column(DateTime, nullable=True)
    payment_terms = Column(String(100), nullable=True)
    purchase_order_number = Column(String(100), nullable=True)
    
    raw_text = Column(Text, nullable=True)  # Full extracted text from OCR
    ocr_metadata = Column(JSON, nullable=True)  # Additional OCR metadata
    
    confidence_score = Column(Float, nullable=True)  # OCR confidence
    extraction_date = Column(DateTime, default=datetime.utcnow, nullable=False)
    is_validated = Column(Boolean, default=False)
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


class InvoiceLineItem(Base):
    """Line items within invoices"""
    __tablename__ = "invoice_line_items"

    id = Column(Integer, primary_key=True, index=True)
    invoice_id = Column(Integer, nullable=False, index=True)
    
    item_description = Column(String(500), nullable=True)
    quantity = Column(Float, nullable=True)
    unit_price = Column(Float, nullable=True)
    amount = Column(Float, nullable=True)
    tax_percentage = Column(Float, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)


class OCRLog(Base):
    """Logging table for OCR processing details"""
    __tablename__ = "ocr_logs"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, nullable=False, index=True)
    ocr_engine = Column(String(50), nullable=False)  # pytesseract, easyocr, etc.
    processing_time = Column(Float, nullable=True)  # in seconds
    language_detected = Column(String(50), nullable=True)
    raw_output = Column(Text, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
