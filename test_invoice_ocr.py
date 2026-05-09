#!/usr/bin/env python3
"""
Test Script for Invoice OCR System
Tests the OCR extraction with a real Indian invoice
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_ocr_direct():
    """Test OCR directly without API"""
    print("=" * 80)
    print("INVOICE OCR SYSTEM - DIRECT TEST")
    print("=" * 80)
    
    try:
        from OCR import ImagePreprocessor, OCRProcessor, InvoiceDataExtractor
        from config import Settings
        print("✅ Successfully imported OCR modules\n")
        
        # Get settings
        settings = Settings()
        print(f"Configuration loaded:")
        print(f"  - OCR Engine: {settings.OCR_ENGINE}")
        print(f"  - Languages: {settings.OCR_LANGUAGES}")
        print(f"  - Confidence Threshold: {settings.OCR_CONFIDENCE_THRESHOLD}\n")
        
        # Initialize OCR processor
        print("Initializing OCR processor...")
        ocr_processor = OCRProcessor(engine=settings.OCR_ENGINE)
        print("✅ OCR processor initialized\n")
        
        # Check for test invoice image
        invoice_image_path = "green_gold_invoice.jpg"  # Save uploaded image with this name
        
        if not os.path.exists(invoice_image_path):
            print(f"⚠️  Invoice image not found: {invoice_image_path}")
            print("\nTo test:")
            print(f"1. Save your invoice image as '{invoice_image_path}' in this folder")
            print(f"2. Run this script again")
            return
        
        print(f"Found invoice image: {invoice_image_path}\n")
        
        # Preprocess image
        print("Step 1: Preprocessing image...")
        from PIL import Image
        import cv2
        
        # Read image
        img = cv2.imread(invoice_image_path)
        if img is None:
            print(f"❌ Failed to read image: {invoice_image_path}")
            return
        
        # Preprocess
        preprocessed = ImagePreprocessor.preprocess_for_ocr(img)
        print("✅ Image preprocessed\n")
        
        # Extract text
        print("Step 2: Extracting text using OCR...")
        print("(This may take a moment on first run...)\n")
        
        text, metadata = ocr_processor.extract_text(preprocessed)
        
        print("✅ Text extracted successfully\n")
        print(f"Extraction Details:")
        print(f"  - Engine: {metadata.get('engine')}")
        print(f"  - Average Confidence: {metadata.get('avg_confidence', 0):.2%}")
        print(f"  - Language: {metadata.get('language', 'Unknown')}\n")
        
        # Parse structured data
        print("Step 3: Parsing structured invoice data...\n")
        extractor = InvoiceDataExtractor()
        
        # Extract company info
        print("🏢 COMPANY INFORMATION:")
        company_info = extractor.find_vendor_info(text)
        print(f"  Company Name: {company_info.get('name', 'NOT FOUND')}")
        print(f"  Address: {company_info.get('address', 'NOT FOUND')}")
        print(f"  Phone: {company_info.get('phone', 'NOT FOUND')}")
        print(f"  Email: {company_info.get('email', 'NOT FOUND')}\n")
        
        # Extract invoice number
        print("📋 INVOICE DETAILS:")
        invoice_number = extractor.find_invoice_number(text)
        print(f"  Invoice Number: {invoice_number}\n")
        
        # Extract dates
        print("📅 DATES:")
        dates = extractor.find_dates(text)
        print(f"  Invoice Date: {dates.get('invoice_date', 'NOT FOUND')}")
        print(f"  Due Date: {dates.get('due_date', 'NOT FOUND')}\n")
        
        # Extract customer info
        print("👤 CUSTOMER INFORMATION:")
        customer_info = extractor.find_customer_info(text)
        print(f"  Customer Name: {customer_info.get('name', 'NOT FOUND')}")
        print(f"  Phone: {customer_info.get('phone', 'NOT FOUND')}")
        print(f"  Address: {customer_info.get('address', 'NOT FOUND')}\n")
        
        # Extract amounts (Indian tax system)
        print("💰 AMOUNT & TAX INFORMATION:")
        amounts = extractor.find_amounts(text)
        print(f"  Subtotal: ₹{amounts.get('subtotal', 0):.2f}")
        print(f"  SGST (State): ₹{amounts.get('sgst_amount', 0):.2f} ({amounts.get('sgst_percentage', 0):.1f}%)")
        print(f"  CGST (Central): ₹{amounts.get('cgst_amount', 0):.2f} ({amounts.get('cgst_percentage', 0):.1f}%)")
        print(f"  IGST (Integrated): ₹{amounts.get('igst_amount', 0):.2f} ({amounts.get('igst_percentage', 0):.1f}%)")
        print(f"  Discount: ₹{amounts.get('discount', 0):.2f}")
        print(f"  Total Amount: ₹{amounts.get('total_amount_to_be_paid', 0):.2f}\n")
        
        # Show extracted text sample
        print("=" * 80)
        print("EXTRACTED TEXT (First 1000 characters):")
        print("=" * 80)
        print(text[:1000])
        print(f"\n... [Total: {len(text)} characters] ...\n")
        
        # Summary
        print("=" * 80)
        print("✅ TEST COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print("\nNext Steps:")
        print("1. Review extracted data above")
        print("2. If data is incomplete, check the 'EXTRACTED TEXT' section")
        print("3. Adjust OCR patterns in OCR.py if needed")
        print("4. To use via API, run: python main.py")
        print("\n")
        
    except ImportError as e:
        print(f"❌ Import Error: {e}")
        print("\nThis error usually means a dependency is missing.")
        print("Try installing: pip install -r requirements.txt")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()


def test_api_upload():
    """Test invoice upload via API"""
    print("\n" + "=" * 80)
    print("INVOICE OCR SYSTEM - API TEST")
    print("=" * 80)
    
    try:
        import requests
        
        invoice_image_path = "green_gold_invoice.jpg"
        
        if not os.path.exists(invoice_image_path):
            print(f"⚠️  Invoice image not found: {invoice_image_path}")
            return
        
        print("\nMake sure the server is running:")
        print("  python main.py")
        print("or")
        print("  uvicorn main:app --reload\n")
        
        # Try to upload
        print("Attempting to connect to API...")
        
        try:
            response = requests.get("http://localhost:8000/health", timeout=5)
            print("✅ API is running\n")
        except requests.exceptions.ConnectionError:
            print("⚠️  API is not running")
            print("\nTo run API tests:")
            print("1. Open another terminal")
            print("2. Run: python main.py")
            print("3. Return here and run this script again")
            return
        
        # Upload invoice
        print("Uploading invoice...")
        with open(invoice_image_path, "rb") as f:
            files = {"file": f}
            response = requests.post("http://localhost:8000/api/upload", files=files)
        
        if response.status_code == 200:
            data = response.json()
            doc_id = data.get("id")
            print(f"✅ Upload successful - Document ID: {doc_id}\n")
            
            # Process document
            print("Processing invoice...")
            response = requests.post(f"http://localhost:8000/api/process/{doc_id}")
            
            if response.status_code == 200:
                print("✅ Processing started\n")
                
                # Wait and retrieve
                import time
                time.sleep(3)
                
                response = requests.get(f"http://localhost:8000/api/invoices?document_id={doc_id}")
                if response.status_code == 200:
                    invoices = response.json()
                    if invoices:
                        invoice = invoices[0]
                        print("✅ Invoice extracted successfully!\n")
                        print("Extracted Data:")
                        print(f"  Company: {invoice.get('company_name')}")
                        print(f"  Invoice #: {invoice.get('invoice_number')}")
                        print(f"  Customer: {invoice.get('customer_name')}")
                        print(f"  Amount: ₹{invoice.get('total_amount_to_be_paid', 0):.2f}")
                        print(f"  Confidence: {invoice.get('confidence_score', 0):.2%}\n")
        else:
            print(f"❌ Upload failed: {response.status_code}")
            print(response.text)
            
    except ImportError:
        print("⚠️  requests library not installed")
        print("Install with: pip install requests")
    except Exception as e:
        print(f"❌ Error: {e}")


def main():
    """Main test function"""
    print("\n🚀 INVOICE OCR SYSTEM - TEST SUITE\n")
    
    # Test 1: Direct OCR
    test_ocr_direct()
    
    # Test 2: API (optional)
    input_str = input("\nDo you want to test via API? (requires server running) [y/n]: ").strip().lower()
    if input_str == 'y':
        test_api_upload()


if __name__ == "__main__":
    main()
