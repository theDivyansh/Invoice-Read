from fastapi import FastAPI, File, UploadFile, Depends, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.exceptions import RequestValidationError
from sqlalchemy.orm import Session
from typing import List, Optional
import logging
from datetime import datetime

from config import settings
from database import get_db, init_db
from models import Document, Invoice, InvoiceLineItem, OCRLog, ProcessingStatusEnum
from schemas import (
    DocumentResponse,
    FileUploadResponse,
    ProcessedDocumentResponse,
    InvoiceResponse,
    InvoiceUpdate,
    BatchProcessResponse,
)
from OCR import OCRProcessor, ImagePreprocessor, InvoiceDataExtractor
from utils import FileManager, PDFProcessor, UploadedFileProcessor
from structurer import get_structurer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Invoice OCR System - Extract and store invoice data from images and PDFs"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==================== Custom Exception Handlers ====================
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    """Custom handler for validation errors"""
    errors = []
    for error in exc.errors():
        errors.append({
            "field": ".".join(str(x) for x in error["loc"][1:]),
            "message": error["msg"],
            "type": error["type"]
        })
    
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Validation error",
            "errors": errors if errors else [{"message": str(exc)}]
        }
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Custom handler for HTTP exceptions"""
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "status_code": exc.status_code
        }
    )


# Initialize database on startup
@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    init_db()
    logger.info("Database initialized")
    FileManager.ensure_upload_dir()
    logger.info("Upload directory ensured")


# ==================== Health Check ====================
@app.get("/health", tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.APP_VERSION
    }


# ==================== Document Upload ====================
@app.post("/api/upload", response_model=FileUploadResponse, tags=["Upload"])
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    """
    Upload a document (PDF or Image)
    - Validate file
    - Save to database
    - Return document ID for processing
    """
    try:
        # Read file content
        content = await file.read()
        file_size = len(content)

        # Validate file
        is_valid, validation_msg = FileManager.validate_file(file.filename, file_size)
        if not is_valid:
            raise HTTPException(status_code=400, detail=validation_msg)

        # Save file
        saved_filename, file_path = FileManager.save_uploaded_file(content, file.filename)
        
        # Get document type
        doc_type = UploadedFileProcessor.get_document_type(file_path)

        # Create document record
        document = Document(
            filename=saved_filename,
            original_filename=file.filename,
            file_path=file_path,
            file_type=doc_type,
            file_size=file_size,
            status=ProcessingStatusEnum.PENDING
        )
        db.add(document)
        db.commit()
        db.refresh(document)

        logger.info(f"Document uploaded: ID={document.id}, Filename={saved_filename}")

        return FileUploadResponse(
            id=document.id,
            filename=saved_filename,
            original_filename=file.filename,
            message="Document uploaded successfully. Ready for processing."
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


# ==================== Process Document ====================
@app.post("/api/process/{document_id}", response_model=ProcessedDocumentResponse, tags=["Processing"])
async def process_document(
    document_id: int,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db)
):
    """
    Process uploaded document for OCR extraction
    - Extract text from images
    - Parse invoice data
    - Store in database
    """
    try:
        # Get document
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        # Update status to processing
        document.status = ProcessingStatusEnum.PROCESSING
        db.commit()

        # Add background task for processing
        background_tasks.add_task(
            process_document_background,
            document_id=document_id,
            db=db
        )

        return ProcessedDocumentResponse(
            document_id=document.id,
            invoice_id=None,
            status="processing",
            message="Document is being processed in the background"
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing failed: {str(e)}")


def process_document_background(document_id: int, db: Session):
    """Background task to process document"""
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            logger.error(f"Document not found: {document_id}")
            return

        # Process file (PDF to images or image directly)
        image_paths, doc_type = UploadedFileProcessor.process_file(document.file_path)

        # Initialize OCR processor
        ocr_processor = OCRProcessor(engine=settings.OCR_ENGINE)

        # Extract text from all images
        all_text = ""
        total_confidence = 0
        image_count = len(image_paths)

        for idx, image_path in enumerate(image_paths):
            logger.info(f"Processing image {idx + 1}/{image_count}: {image_path}")
            
            # Extract text
            text, metadata = ocr_processor.extract_text(image_path, preprocess=settings.ENABLE_PREPROCESSING)
            all_text += f"\n--- Page {idx + 1} ---\n{text}"
            total_confidence += metadata.get("average_confidence", 0)

            # Log OCR details
            ocr_log = OCRLog(
                document_id=document_id,
                ocr_engine=settings.OCR_ENGINE,
                processing_time=metadata.get("processing_time", 0),
                language_detected=",".join(settings.OCR_LANGUAGES),
                raw_output=text[:1000]  # Store first 1000 chars
            )
            db.add(ocr_log)

        # Calculate average confidence
        avg_confidence = total_confidence / image_count if image_count > 0 else 0

        # ===== USE CLAUDE AI FOR INTELLIGENT STRUCTURING =====
        logger.info("Using Claude AI to structure invoice data...")
        structurer = get_structurer()
        structured_data = structurer.structure_invoice_data(all_text)
        
        # Use Claude-extracted data or fallback to regex
        if structured_data and structured_data.get('company_name'):
            logger.info("✅ Successfully structured data using Claude AI")
            invoice_data = structured_data
        else:
            logger.info("Claude extraction incomplete, using fallback regex patterns...")
            # Fallback to traditional regex extraction
            company_info = InvoiceDataExtractor.find_vendor_info(all_text)
            customer_info = InvoiceDataExtractor.find_customer_info(all_text)
            amounts = InvoiceDataExtractor.find_amounts(all_text)
            dates = InvoiceDataExtractor.find_dates(all_text)
            invoice_number = InvoiceDataExtractor.find_invoice_number(all_text)
            
            invoice_data = {
                "company_name": company_info.get("name"),
                "company_address": company_info.get("address"),
                "invoice_number": invoice_number,
                "invoice_date": dates.get("invoice_date"),
                "customer_name": customer_info.get("name"),
                "customer_phone": customer_info.get("phone"),
                "customer_address": customer_info.get("address"),
                "date_of_product_received": None,
                "subtotal_amount": amounts.get("subtotal"),
                "sgst_amount": amounts.get("sgst_amount"),
                "sgst_percentage": amounts.get("sgst_percentage"),
                "cgst_amount": amounts.get("cgst_amount"),
                "cgst_percentage": amounts.get("cgst_percentage"),
                "igst_amount": amounts.get("igst_amount"),
                "igst_percentage": amounts.get("igst_percentage"),
                "discount_amount": amounts.get("discount"),
                "total_amount_to_be_paid": amounts.get("total_amount_to_be_paid"),
                "currency": "INR",
            }

        # Create invoice record with new schema
        invoice = Invoice(
            document_id=document_id,
            
            # Company Schema
            company_name=invoice_data.get("company_name"),
            company_address=invoice_data.get("company_address"),
            invoice_number=invoice_data.get("invoice_number"),
            invoice_date=invoice_data.get("invoice_date"),
            
            # Customer Schema
            customer_name=invoice_data.get("customer_name"),
            customer_phone=invoice_data.get("customer_phone"),
            customer_address=invoice_data.get("customer_address"),
            date_of_product_received=invoice_data.get("date_of_product_received"),
            
            # Amount Schema (Indian Tax System)
            subtotal_amount=invoice_data.get("subtotal_amount"),
            sgst_amount=invoice_data.get("sgst_amount"),
            sgst_percentage=invoice_data.get("sgst_percentage"),
            cgst_amount=invoice_data.get("cgst_amount"),
            cgst_percentage=invoice_data.get("cgst_percentage"),
            igst_amount=invoice_data.get("igst_amount"),
            igst_percentage=invoice_data.get("igst_percentage"),
            discount_amount=invoice_data.get("discount_amount"),
            total_amount_to_be_paid=invoice_data.get("total_amount_to_be_paid"),
            
            # Legacy fields for backward compatibility
            vendor_name=invoice_data.get("company_name"),
            vendor_address=invoice_data.get("company_address"),
            vendor_phone=invoice_data.get("vendor_phone"),
            vendor_email=invoice_data.get("vendor_email"),
            due_date=invoice_data.get("due_date"),
            
            raw_text=all_text,
            confidence_score=avg_confidence,
            ocr_metadata={
                "pages_processed": image_count,
                "document_type": doc_type,
                "extraction_method": invoice_data.get("extraction_method", "claude_ai"),
                "using_ai_structuring": settings.USE_AI_STRUCTURING,
                "ocr_engine": settings.OCR_ENGINE,
                "extracted_data": {
                    "company": {
                        "name": invoice_data.get("company_name"),
                        "address": invoice_data.get("company_address")
                    },
                    "customer": {
                        "name": invoice_data.get("customer_name"),
                        "phone": invoice_data.get("customer_phone")
                    },
                    "invoice": {
                        "number": invoice_data.get("invoice_number"),
                        "date": str(invoice_data.get("invoice_date")) if invoice_data.get("invoice_date") else None
                    },
                    "amounts": {
                        "total": invoice_data.get("total_amount_to_be_paid"),
                        "sgst": invoice_data.get("sgst_amount"),
                        "cgst": invoice_data.get("cgst_amount")
                    }
                }
            }
        )
        db.add(invoice)
        db.flush()

        # Update document status
        document.status = ProcessingStatusEnum.COMPLETED
        db.commit()

        logger.info(f"Document {document_id} processed successfully")

        # Cleanup temporary images if PDF
        if doc_type == "pdf":
            UploadedFileProcessor.cleanup_temp_images(image_paths)

    except Exception as e:
        logger.error(f"Background processing error for document {document_id}: {e}")
        document = db.query(Document).filter(Document.id == document_id).first()
        if document:
            document.status = ProcessingStatusEnum.FAILED
            document.error_message = str(e)
            db.commit()


# ==================== Retrieve Invoice ====================
@app.get("/api/invoices/{invoice_id}", response_model=InvoiceResponse, tags=["Invoices"])
async def get_invoice(invoice_id: int, db: Session = Depends(get_db)):
    """Get extracted invoice data"""
    try:
        invoice = db.query(Invoice).filter(Invoice.id == invoice_id).first()
        if not invoice:
            raise HTTPException(status_code=404, detail="Invoice not found")

        return InvoiceResponse.from_orm(invoice)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving invoice: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve invoice")


# ==================== Update Invoice ====================
@app.put("/api/invoices/{invoice_id}", response_model=InvoiceResponse, tags=["Invoices"])
async def update_invoice(
    invoice_id: int,
    invoice_data: InvoiceUpdate,
    db: Session = Depends(get_db)
):
    """Update invoice data (for corrections)"""
    try:
        invoice = db.query(Invoice).filter(Invoice.id == invoice_id).first()
        if not invoice:
            raise HTTPException(status_code=404, detail="Invoice not found")

        # Update fields
        for field, value in invoice_data.dict(exclude_unset=True).items():
            setattr(invoice, field, value)

        invoice.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(invoice)

        return InvoiceResponse.from_orm(invoice)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating invoice: {e}")
        raise HTTPException(status_code=500, detail="Failed to update invoice")


# ==================== List Invoices ====================
@app.get("/api/invoices", response_model=List[InvoiceResponse], tags=["Invoices"])
async def list_invoices(
    skip: int = 0,
    limit: int = 10,
    vendor_name: Optional[str] = None,
    db: Session = Depends(get_db)
):
    """List all invoices with optional filtering"""
    try:
        query = db.query(Invoice)

        if vendor_name:
            query = query.filter(Invoice.vendor_name.ilike(f"%{vendor_name}%"))

        invoices = query.offset(skip).limit(limit).all()
        return [InvoiceResponse.from_orm(inv) for inv in invoices]

    except Exception as e:
        logger.error(f"Error listing invoices: {e}")
        raise HTTPException(status_code=500, detail="Failed to list invoices")


# ==================== Get Document ====================
@app.get("/api/documents/{document_id}", response_model=DocumentResponse, tags=["Documents"])
async def get_document(document_id: int, db: Session = Depends(get_db)):
    """Get document information and processing status"""
    try:
        document = db.query(Document).filter(Document.id == document_id).first()
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")

        return DocumentResponse.from_orm(document)

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error retrieving document: {e}")
        raise HTTPException(status_code=500, detail="Failed to retrieve document")


# ==================== Statistics ====================
@app.get("/api/stats", tags=["Statistics"])
async def get_statistics(db: Session = Depends(get_db)):
    """Get system statistics"""
    try:
        total_documents = db.query(Document).count()
        total_invoices = db.query(Invoice).count()
        processed_documents = db.query(Document).filter(
            Document.status == ProcessingStatusEnum.COMPLETED
        ).count()
        failed_documents = db.query(Document).filter(
            Document.status == ProcessingStatusEnum.FAILED
        ).count()

        return {
            "total_documents": total_documents,
            "processed_documents": processed_documents,
            "failed_documents": failed_documents,
            "total_invoices": total_invoices,
            "processing_success_rate": (processed_documents / total_documents * 100) if total_documents > 0 else 0
        }

    except Exception as e:
        logger.error(f"Error getting statistics: {e}")
        raise HTTPException(status_code=500, detail="Failed to get statistics")


# ==================== Error Handlers ====================
@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": exc.detail}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info"
    )
