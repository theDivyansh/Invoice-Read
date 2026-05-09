#!/usr/bin/env python3
"""
Quick Invoice OCR Test - Direct Processing
Tests OCR extraction with invoice image
"""

import sys
import os
from pathlib import Path

# Add current directory to path
sys.path.insert(0, str(Path(__file__).parent))

def test_with_image_file(image_path):
    """Test OCR with provided image file"""
    print("=" * 80)
    print("INVOICE OCR TEST - PROCESSING IMAGE")
    print("=" * 80)
    
    if not os.path.exists(image_path):
        print(f"❌ Error: Image file not found: {image_path}")
        print("\nPlease save your invoice image as 'green_gold_invoice.jpg'")
        print(f"Location: {Path(image_path).absolute()}")
        return False
    
    try:
        print(f"\n📄 Processing: {image_path}")
        print(f"File size: {os.path.getsize(image_path) / 1024:.1f} KB\n")
        
        from OCR import ImagePreprocessor, OCRProcessor, InvoiceDataExtractor
        from config import Settings
        import cv2
        
        # Get settings
        settings = Settings()
        
        # Read image
        print("Step 1: Loading image...")
        img = cv2.imread(image_path)
        if img is None:
            print(f"❌ Failed to read image")
            return False
        
        print(f"✅ Image loaded: {img.shape[1]}x{img.shape[0]} pixels\n")
        
        # Preprocess
        print("Step 2: Preprocessing image...")
        preprocessed = ImagePreprocessor.preprocess_for_ocr(img)
        print("✅ Image preprocessed\n")
        
        # Initialize OCR
        print("Step 3: Initializing OCR engine...")
        ocr_processor = OCRProcessor(engine=settings.OCR_ENGINE)
        print("✅ OCR engine ready\n")
        
        # Extract text
        print("Step 4: Extracting text (this may take a moment)...")
        text, metadata = ocr_processor.extract_text(preprocessed)
        print("✅ Text extracted\n")
        
        # Parse data
        print("Step 5: Parsing invoice data...\n")
        extractor = InvoiceDataExtractor()
        
        # Extract all components
        company_info = extractor.find_vendor_info(text)
        customer_info = extractor.find_customer_info(text)
        invoice_number = extractor.find_invoice_number(text)
        dates = extractor.find_dates(text)
        amounts = extractor.find_amounts(text)
        
        # Display results
        print("=" * 80)
        print("✅ EXTRACTION RESULTS")
        print("=" * 80)
        
        print("\n🏢 COMPANY INFORMATION:")
        print(f"  Name:     {company_info.get('name', '❌ NOT FOUND')}")
        print(f"  Address:  {company_info.get('address', '❌ NOT FOUND')}")
        print(f"  Phone:    {company_info.get('phone', '❌ NOT FOUND')}")
        print(f"  Email:    {company_info.get('email', '❌ NOT FOUND')}")
        
        print("\n📋 INVOICE DETAILS:")
        print(f"  Invoice #: {invoice_number if invoice_number else '❌ NOT FOUND'}")
        
        print("\n📅 DATES:")
        print(f"  Invoice Date: {dates.get('invoice_date', '❌ NOT FOUND')}")
        print(f"  Due Date:     {dates.get('due_date', '❌ NOT FOUND')}")
        
        print("\n👤 CUSTOMER INFORMATION:")
        print(f"  Name:     {customer_info.get('name', '❌ NOT FOUND')}")
        print(f"  Phone:    {customer_info.get('phone', '❌ NOT FOUND')}")
        print(f"  Address:  {customer_info.get('address', '❌ NOT FOUND')}")
        
        print("\n💰 AMOUNT & TAX INFORMATION (Indian GST):")
        print(f"  Subtotal:                ₹{amounts.get('subtotal', 0):.2f}")
        print(f"  SGST (State GST):        ₹{amounts.get('sgst_amount', 0):.2f} @ {amounts.get('sgst_percentage', 0):.1f}%")
        print(f"  CGST (Central GST):      ₹{amounts.get('cgst_amount', 0):.2f} @ {amounts.get('cgst_percentage', 0):.1f}%")
        print(f"  IGST (Integrated GST):   ₹{amounts.get('igst_amount', 0):.2f} @ {amounts.get('igst_percentage', 0):.1f}%")
        print(f"  Discount:                ₹{amounts.get('discount', 0):.2f}")
        print(f"  Total Amount to Pay:     ₹{amounts.get('total_amount_to_be_paid', 0):.2f}")
        
        print("\n📊 EXTRACTION QUALITY:")
        print(f"  Average Confidence: {metadata.get('avg_confidence', 0):.2%}")
        print(f"  OCR Engine: {metadata.get('engine', 'Unknown')}")
        print(f"  Language: {metadata.get('language', 'Unknown')}")
        
        # Show text sample
        print("\n" + "=" * 80)
        print("📜 EXTRACTED TEXT (First 500 characters):")
        print("=" * 80)
        print(text[:500])
        if len(text) > 500:
            print(f"\n... [Total: {len(text)} characters] ...\n")
        
        print("=" * 80)
        print("✅ TEST COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print("\nNext Steps:")
        print("1. Review the extracted data above")
        print("2. If any fields are missing, check the 'EXTRACTED TEXT' section")
        print("3. To adjust extraction patterns, edit OCR.py")
        print("4. To use via FastAPI, run: python main.py")
        print("\n")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function"""
    print("\n🚀 INVOICE OCR QUICK TEST\n")
    
    # Check for invoice image
    invoice_path = "green_gold_invoice.jpg"
    
    if not os.path.exists(invoice_path):
        print(f"⚠️  Invoice image not found!\n")
        print(f"Expected location: {Path(invoice_path).absolute()}\n")
        print("INSTRUCTIONS TO TEST:")
        print("=" * 80)
        print("1. Save your invoice image with the name: green_gold_invoice.jpg")
        print("2. Place it in this folder:")
        print(f"   {Path('.').absolute()}")
        print("3. Run this script again:")
        print("   python test_quick.py")
        print("=" * 80)
        print("\nOR use the FastAPI web interface:")
        print("1. Run: python main.py")
        print("2. Open: http://localhost:8000/docs")
        print("3. Upload your invoice in the Swagger UI")
        print("\n")
        return
    
    # Test with image
    success = test_with_image_file(invoice_path)
    
    if success:
        print("\n💡 TIP: To process multiple invoices via API, run:")
        print("   python main.py")


if __name__ == "__main__":
    main()
