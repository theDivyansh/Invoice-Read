"""
AI-Powered Invoice Data Structuring using Anthropic Claude API
Intelligently extracts and structures invoice data from raw OCR text
"""

import json
import logging
from typing import Dict, Any, Optional
from datetime import datetime
from anthropic import Anthropic

from config import settings

logger = logging.getLogger(__name__)


class InvoiceStructurer:
    """
    Uses Claude API to intelligently structure invoice data
    Converts raw OCR text into structured Indian invoice format
    """
    
    def __init__(self):
        """Initialize the structurer with Anthropic client"""
        if not settings.ANTHROPIC_API_KEY:
            logger.warning("Anthropic API key not configured")
            self.client = None
        else:
            self.client = Anthropic(api_key=settings.ANTHROPIC_API_KEY)
    
    def structure_invoice_data(self, raw_text: str) -> Dict[str, Any]:
        """
        Use Claude to structure raw OCR text into Indian invoice schema
        
        Args:
            raw_text: Raw extracted text from OCR
            
        Returns:
            Structured invoice data matching Indian schema
        """
        if not self.client:
            logger.warning("AI structuring disabled - using fallback extraction")
            return self._fallback_extraction(raw_text)
        
        try:
            prompt = self._create_extraction_prompt(raw_text)
            
            message = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=2000,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            # Extract JSON from response
            response_text = message.content[0].text
            
            # Parse JSON from Claude's response
            structured_data = self._parse_claude_response(response_text)
            
            logger.info("✅ Successfully structured invoice data using Claude")
            return structured_data
            
        except Exception as e:
            logger.error(f"Error structuring data with Claude: {e}")
            return self._fallback_extraction(raw_text)
    
    def _create_extraction_prompt(self, raw_text: str) -> str:
        """Create a detailed prompt for Claude to structure invoice data"""
        
        prompt = f"""
You are an expert at parsing Indian invoices. Extract and structure the following invoice text into a JSON object.

IMPORTANT: You are extracting from an Indian invoice with GST (Goods and Services Tax) that includes:
- SGST (State Goods and Services Tax)
- CGST (Central Goods and Services Tax) 
- IGST (Integrated Goods and Services Tax - for inter-state)

RAW INVOICE TEXT:
{raw_text}

Extract ALL information and return ONLY a valid JSON object (no markdown, no extra text) with this exact structure:
{{
    "company": {{
        "name": "Company name issuing the invoice",
        "address": "Company address",
        "gstin": "GSTIN/Tax ID if available",
        "phone": "Contact phone if available",
        "email": "Email if available"
    }},
    "customer": {{
        "name": "Customer/Buyer name",
        "phone": "Customer phone number",
        "address": "Customer address",
        "gstin": "Customer GSTIN if available",
        "date_of_product_received": "Date in YYYY-MM-DD format or null"
    }},
    "invoice": {{
        "invoice_number": "Invoice number/ID",
        "invoice_date": "Date in YYYY-MM-DD format",
        "due_date": "Due date in YYYY-MM-DD format or null"
    }},
    "amounts": {{
        "subtotal_amount": numerical amount before tax,
        "sgst_amount": SGST amount (State GST),
        "sgst_percentage": SGST percentage,
        "cgst_amount": CGST amount (Central GST),
        "cgst_percentage": CGST percentage,
        "igst_amount": IGST amount (Integrated GST) or null,
        "igst_percentage": IGST percentage or null,
        "discount_amount": discount if any,
        "total_amount_to_be_paid": final total amount,
        "currency": "INR"
    }},
    "line_items": [
        {{
            "description": "Item description",
            "quantity": number,
            "unit_price": number,
            "amount": number,
            "tax_percentage": tax percentage if mentioned
        }}
    ],
    "notes": "Any additional notes or observations"
}}

RULES:
1. ALL amounts should be NUMBERS (not strings)
2. ALL dates should be in YYYY-MM-DD format or null
3. For GST: If only SGST and CGST are shown (same state), IGST should be null
4. If IGST is shown (inter-state), SGST and CGST should be null
5. Extract exact values found in the invoice
6. For missing fields, use null
7. Return ONLY the JSON object, nothing else
"""
        
        return prompt
    
    def _parse_claude_response(self, response_text: str) -> Dict[str, Any]:
        """Parse JSON response from Claude"""
        try:
            # Try to find JSON in the response
            start_idx = response_text.find('{')
            end_idx = response_text.rfind('}') + 1
            
            if start_idx != -1 and end_idx > start_idx:
                json_str = response_text[start_idx:end_idx]
                data = json.loads(json_str)
                
                # Map Claude's response to our schema
                return self._map_to_invoice_schema(data)
            else:
                logger.warning("Could not find JSON in Claude response")
                return {}
                
        except json.JSONDecodeError as e:
            logger.error(f"Failed to parse JSON from Claude: {e}")
            return {}
    
    def _map_to_invoice_schema(self, claude_data: Dict[str, Any]) -> Dict[str, Any]:
        """Map Claude's extracted data to our Invoice schema"""
        
        company = claude_data.get('company', {})
        customer = claude_data.get('customer', {})
        invoice = claude_data.get('invoice', {})
        amounts = claude_data.get('amounts', {})
        
        return {
            # Company Schema
            "company_name": company.get('name'),
            "company_address": company.get('address'),
            "invoice_number": invoice.get('invoice_number'),
            "invoice_date": self._parse_date(invoice.get('invoice_date')),
            
            # Customer Schema
            "customer_name": customer.get('name'),
            "customer_phone": customer.get('phone'),
            "customer_address": customer.get('address'),
            "date_of_product_received": self._parse_date(customer.get('date_of_product_received')),
            
            # Amount Schema (Indian Tax)
            "subtotal_amount": self._parse_float(amounts.get('subtotal_amount')),
            "sgst_amount": self._parse_float(amounts.get('sgst_amount')),
            "sgst_percentage": self._parse_float(amounts.get('sgst_percentage')),
            "cgst_amount": self._parse_float(amounts.get('cgst_amount')),
            "cgst_percentage": self._parse_float(amounts.get('cgst_percentage')),
            "igst_amount": self._parse_float(amounts.get('igst_amount')),
            "igst_percentage": self._parse_float(amounts.get('igst_percentage')),
            "discount_amount": self._parse_float(amounts.get('discount_amount')),
            "total_amount_to_be_paid": self._parse_float(amounts.get('total_amount_to_be_paid')),
            "currency": amounts.get('currency', 'INR'),
            
            # Metadata
            "raw_text": None,  # Will be set separately
            "confidence_score": 0.95,  # Claude extraction is generally high confidence
            "is_validated": False,
            "line_items": claude_data.get('line_items', []),
            "extraction_method": "claude_ai"
        }
    
    def _parse_date(self, date_str: Optional[str]) -> Optional[datetime]:
        """Parse date string to datetime"""
        if not date_str or date_str.lower() == 'null':
            return None
        
        try:
            # Try YYYY-MM-DD format first
            return datetime.strptime(date_str, '%Y-%m-%d')
        except (ValueError, TypeError):
            try:
                # Try DD-MM-YYYY format
                return datetime.strptime(date_str, '%d-%m-%Y')
            except (ValueError, TypeError):
                logger.warning(f"Could not parse date: {date_str}")
                return None
    
    def _parse_float(self, value: Any) -> Optional[float]:
        """Parse value to float"""
        if value is None or value == 'null':
            return None
        
        try:
            if isinstance(value, (int, float)):
                return float(value)
            elif isinstance(value, str):
                # Remove currency symbols and commas
                clean_value = value.replace('₹', '').replace('Rs.', '').replace(',', '').strip()
                return float(clean_value) if clean_value else None
            return None
        except (ValueError, TypeError):
            logger.warning(f"Could not parse float: {value}")
            return None
    
    def _fallback_extraction(self, raw_text: str) -> Dict[str, Any]:
        """Fallback extraction when Claude API is unavailable"""
        logger.info("Using fallback extraction (AI not available)")
        return {
            "company_name": None,
            "company_address": None,
            "invoice_number": None,
            "invoice_date": None,
            "customer_name": None,
            "customer_phone": None,
            "customer_address": None,
            "date_of_product_received": None,
            "subtotal_amount": None,
            "sgst_amount": None,
            "sgst_percentage": None,
            "cgst_amount": None,
            "cgst_percentage": None,
            "igst_amount": None,
            "igst_percentage": None,
            "discount_amount": None,
            "total_amount_to_be_paid": None,
            "currency": "INR",
            "confidence_score": 0.5,
            "is_validated": False,
            "line_items": [],
            "extraction_method": "fallback"
        }
    
    def validate_and_correct(self, structured_data: Dict[str, Any], user_corrections: Dict[str, Any]) -> Dict[str, Any]:
        """
        Use Claude to validate extracted data and apply user corrections
        
        Args:
            structured_data: Previously extracted structured data
            user_corrections: User-provided corrections
            
        Returns:
            Updated structured data
        """
        if not self.client:
            # Just apply corrections directly
            return {**structured_data, **user_corrections}
        
        try:
            prompt = f"""
You are validating and correcting invoice data. 

PREVIOUSLY EXTRACTED DATA:
{json.dumps(structured_data, indent=2, default=str)}

USER CORRECTIONS:
{json.dumps(user_corrections, indent=2, default=str)}

Merge the corrections with the extracted data, ensuring all amounts are correctly calculated.
If SGST + CGST is present, verify they add up correctly to the total tax.
Return ONLY the corrected JSON object with all fields from the original data plus corrections.
"""
            
            message = self.client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=2000,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ]
            )
            
            response_text = message.content[0].text
            corrected_data = self._parse_claude_response(response_text)
            
            logger.info("✅ Successfully validated and corrected invoice data")
            return corrected_data
            
        except Exception as e:
            logger.error(f"Error validating data with Claude: {e}")
            return {**structured_data, **user_corrections}


# Singleton instance
_structurer = None


def get_structurer() -> InvoiceStructurer:
    """Get or create singleton structurer instance"""
    global _structurer
    if _structurer is None:
        _structurer = InvoiceStructurer()
    return _structurer
