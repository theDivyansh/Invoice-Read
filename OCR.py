import cv2
import numpy as np
from PIL import Image
import io
from typing import Tuple, Optional, Dict, List
import time
import logging
from pathlib import Path
from config import settings

logger = logging.getLogger(__name__)


class ImagePreprocessor:
    """Preprocess images for better OCR results"""

    @staticmethod
    def load_image(image_path: str) -> np.ndarray:
        """Load image using OpenCV"""
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        return img

    @staticmethod
    def resize_image(image: np.ndarray, scale_factor: float = 2.0) -> np.ndarray:
        """Resize image for better OCR accuracy"""
        height, width = image.shape[:2]
        new_width = int(width * scale_factor)
        new_height = int(height * scale_factor)
        resized = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
        return resized

    @staticmethod
    def denoise(image: np.ndarray) -> np.ndarray:
        """Remove noise from image"""
        denoised = cv2.fastNlMeansDenoising(image, None, h=10, templateWindowSize=7, searchWindowSize=21)
        return denoised

    @staticmethod
    def grayscale(image: np.ndarray) -> np.ndarray:
        """Convert to grayscale"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            return gray
        return image

    @staticmethod
    def threshold(image: np.ndarray, method: str = "binary") -> np.ndarray:
        """Apply thresholding"""
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if method == "binary":
            _, thresh = cv2.threshold(image, 150, 255, cv2.THRESH_BINARY)
        elif method == "otsu":
            _, thresh = cv2.threshold(image, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        elif method == "adaptive":
            thresh = cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                          cv2.THRESH_BINARY, 11, 2)
        else:
            thresh = image
        
        return thresh

    @staticmethod
    def deskew(image: np.ndarray) -> np.ndarray:
        """Deskew image using contours"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        coords = np.column_stack(np.where(gray > 0))
        if len(coords) == 0:
            return image
        
        angle = cv2.minAreaRect(cv2.findContours(gray, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[-2])[2]
        
        if angle < -45:
            angle = 90 + angle
        elif angle > 45:
            angle = angle - 90
        
        h, w = image.shape[:2]
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(image, M, (w, h), borderMode=cv2.BORDER_REFLECT)
        
        return rotated

    @staticmethod
    def preprocess_for_ocr(image_path: str, enable_advanced: bool = True) -> np.ndarray:
        """Complete preprocessing pipeline"""
        image = ImagePreprocessor.load_image(image_path)
        
        # Resize
        if settings.PREPROCESS_DPI > 100:
            image = ImagePreprocessor.resize_image(image, scale_factor=1.5)
        
        # Denoise
        image = ImagePreprocessor.denoise(image)
        
        # Grayscale
        image = ImagePreprocessor.grayscale(image)
        
        # Threshold
        image = ImagePreprocessor.threshold(image, method="adaptive")
        
        # Deskew (optional, can slow down processing)
        if enable_advanced:
            try:
                image = ImagePreprocessor.deskew(image)
            except Exception as e:
                logger.warning(f"Deskewing failed: {e}")
        
        return image


class OCRProcessor:
    """OCR Processing using EasyOCR or Pytesseract"""

    def __init__(self, engine: str = "easyocr"):
        self.engine = engine
        self.reader = None
        self._initialize_engine()

    def _initialize_engine(self):
        """Initialize OCR engine"""
        if self.engine == "easyocr":
            try:
                import easyocr
                self.reader = easyocr.Reader(settings.OCR_LANGUAGES, gpu=False)
                logger.info("EasyOCR engine initialized")
            except ImportError:
                logger.error("EasyOCR not installed. Install with: pip install easyocr")
                raise
        elif self.engine == "pytesseract":
            try:
                import pytesseract
                logger.info("Pytesseract engine initialized")
            except ImportError:
                logger.error("Pytesseract not installed. Install with: pip install pytesseract")
                raise

    def extract_text(self, image_path: str, preprocess: bool = True) -> Tuple[str, Dict]:
        """
        Extract text from image
        Returns: (extracted_text, metadata)
        """
        start_time = time.time()
        metadata = {
            "engine": self.engine,
            "preprocessing": preprocess,
            "confidence_scores": []
        }

        try:
            if preprocess and settings.ENABLE_PREPROCESSING:
                processed_image = ImagePreprocessor.preprocess_for_ocr(image_path)
                # Save preprocessed image temporarily
                temp_path = image_path.replace(".jpg", "_processed.jpg")
                cv2.imwrite(temp_path, processed_image)
                image_to_process = temp_path
            else:
                image_to_process = image_path

            if self.engine == "easyocr":
                text, scores = self._extract_with_easyocr(image_to_process)
                metadata["confidence_scores"] = scores
            else:
                text = self._extract_with_pytesseract(image_to_process)

            metadata["processing_time"] = time.time() - start_time
            metadata["average_confidence"] = np.mean(metadata["confidence_scores"]) if metadata["confidence_scores"] else 0

            if preprocess and Path(temp_path).exists():
                Path(temp_path).unlink()

            return text, metadata

        except Exception as e:
            logger.error(f"OCR extraction failed: {e}")
            metadata["error"] = str(e)
            return "", metadata

    def _extract_with_easyocr(self, image_path: str) -> Tuple[str, List[float]]:
        """Extract text using EasyOCR"""
        results = self.reader.readtext(image_path)
        texts = []
        scores = []

        for result in results:
            text = result[1]
            score = result[2]
            if score >= settings.OCR_CONFIDENCE_THRESHOLD:
                texts.append(text)
                scores.append(score)

        return "\n".join(texts), scores

    def _extract_with_pytesseract(self, image_path: str) -> str:
        """Extract text using Pytesseract"""
        import pytesseract
        from PIL import Image

        image = Image.open(image_path)
        text = pytesseract.image_to_string(image)
        return text

    def extract_text_with_layout(self, image_path: str) -> Dict:
        """Extract text with layout information"""
        if self.engine == "easyocr":
            results = self.reader.readtext(image_path)
            
            layout_data = {
                "texts": [],
                "bounding_boxes": [],
                "confidence_scores": []
            }

            for result in results:
                bbox = result[0]
                text = result[1]
                score = result[2]

                layout_data["texts"].append(text)
                layout_data["bounding_boxes"].append(bbox)
                layout_data["confidence_scores"].append(score)

            return layout_data
        else:
            logger.warning("Layout extraction only supported with EasyOCR")
            text, metadata = self.extract_text(image_path)
            return {
                "texts": [text],
                "bounding_boxes": [],
                "confidence_scores": []
            }


class InvoiceDataExtractor:
    """Extract structured data from invoice text"""

    @staticmethod
    def extract_numbers(text: str) -> List[float]:
        """Extract all numbers from text"""
        import re
        pattern = r'\d+\.?\d*'
        numbers = re.findall(pattern, text)
        return [float(num) for num in numbers]

    @staticmethod
    def find_invoice_number(text: str) -> Optional[str]:
        """Find invoice number"""
        import re
        patterns = [
            r'(?:Invoice|INV|#)\s*:?\s*([A-Z0-9-]+)',
            r'Invoice\s*(?:No\.|Number|#)\s*:?\s*([A-Z0-9-]+)',
            r'([A-Z]{0,3}\d{6,10})',
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1)
        return None

    @staticmethod
    def find_amounts(text: str) -> Dict[str, Optional[float]]:
        """Find monetary amounts (supports Indian tax system)"""
        import re
        amounts = {
            "subtotal": None,
            "sgst_amount": None,
            "sgst_percentage": None,
            "cgst_amount": None,
            "cgst_percentage": None,
            "igst_amount": None,
            "igst_percentage": None,
            "discount": None,
            "total_amount_to_be_paid": None
        }

        # Find subtotal
        subtotal_pattern = r'(?:Subtotal|SUB-TOTAL|Sub Total)\s*:?\s*(?:Rs\.?|₹)?\s*([\d,]+\.?\d*)'
        subtotal_match = re.search(subtotal_pattern, text, re.IGNORECASE)
        if subtotal_match:
            amounts["subtotal"] = float(subtotal_match.group(1).replace(",", ""))

        # Find SGST (State GST) and percentage
        sgst_pattern = r'SGST\s*\(?(\d+(?:\.\d+)?)\s*%?\)?\s*:?\s*(?:Rs\.?|₹)?\s*([\d,]+\.?\d*)'
        sgst_match = re.search(sgst_pattern, text, re.IGNORECASE)
        if sgst_match:
            amounts["sgst_percentage"] = float(sgst_match.group(1))
            amounts["sgst_amount"] = float(sgst_match.group(2).replace(",", ""))
        
        # Find CGST (Central GST) and percentage
        cgst_pattern = r'CGST\s*\(?(\d+(?:\.\d+)?)\s*%?\)?\s*:?\s*(?:Rs\.?|₹)?\s*([\d,]+\.?\d*)'
        cgst_match = re.search(cgst_pattern, text, re.IGNORECASE)
        if cgst_match:
            amounts["cgst_percentage"] = float(cgst_match.group(1))
            amounts["cgst_amount"] = float(cgst_match.group(2).replace(",", ""))
        
        # Find IGST (Integrated GST) and percentage
        igst_pattern = r'IGST\s*\(?(\d+(?:\.\d+)?)\s*%?\)?\s*:?\s*(?:Rs\.?|₹)?\s*([\d,]+\.?\d*)'
        igst_match = re.search(igst_pattern, text, re.IGNORECASE)
        if igst_match:
            amounts["igst_percentage"] = float(igst_match.group(1))
            amounts["igst_amount"] = float(igst_match.group(2).replace(",", ""))

        # Find total to be paid
        total_pattern = r'(?:Total|TOTAL|Total Amount|Amount to be paid|Amount Due)\s*:?\s*(?:Rs\.?|₹)?\s*([\d,]+\.?\d*)'
        total_match = re.search(total_pattern, text, re.IGNORECASE)
        if total_match:
            amounts["total_amount_to_be_paid"] = float(total_match.group(1).replace(",", ""))

        # Find discount
        discount_pattern = r'(?:Discount|DISCOUNT)\s*:?\s*(?:Rs\.?|₹)?\s*([\d,]+\.?\d*)'
        discount_match = re.search(discount_pattern, text, re.IGNORECASE)
        if discount_match:
            amounts["discount"] = float(discount_match.group(1).replace(",", ""))

        return amounts

    @staticmethod
    def find_dates(text: str) -> Dict[str, Optional[str]]:
        """Find invoice and due dates"""
        import re
        from datetime import datetime

        dates = {"invoice_date": None, "due_date": None}

        # Common date patterns
        date_patterns = [
            r'(\d{1,2})[/-](\d{1,2})[/-](\d{2,4})',
            r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\w*\s+(\d{1,2}),?\s+(\d{4})'
        ]

        # Find invoice date
        invoice_date_match = re.search(r'(?:Invoice|Bill)\s*(?:Date|From)\s*:?\s*(.+?)(?:\n|Due)', text, re.IGNORECASE)
        if invoice_date_match:
            dates["invoice_date"] = invoice_date_match.group(1).strip()

        # Find due date
        due_date_match = re.search(r'(?:Due|Payment)\s*(?:Date|By)\s*:?\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
        if due_date_match:
            dates["due_date"] = due_date_match.group(1).strip()

        return dates

    @staticmethod
    def find_customer_info(text: str) -> Dict[str, Optional[str]]:
        """Find customer information"""
        import re

        customer_info = {
            "name": None,
            "phone": None,
            "address": None
        }

        # Find email
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        email_match = re.search(email_pattern, text)

        # Find phone
        phone_pattern = r'(?:\+?91[-.\s]?)?\(?(?:\d{3,4})\)?[-.\s]?(?:\d{3,4})[-.\s]?(?:\d{4,5})'
        phone_match = re.search(phone_pattern, text)
        if phone_match:
            customer_info["phone"] = phone_match.group(0)

        # Find customer name (usually after "Bill To" or "Ship To")
        customer_name_pattern = r'(?:Bill To|Ship To|Customer|Sold To)\s*:?\s*\n?(.+?)(?:\n|$)'
        customer_name_match = re.search(customer_name_pattern, text, re.IGNORECASE)
        if customer_name_match:
            customer_info["name"] = customer_name_match.group(1).strip()

        return customer_info

    @staticmethod
    def find_vendor_info(text: str) -> Dict[str, Optional[str]]:
        """Find company/vendor information"""
        import re

        vendor_info = {
            "name": None,
            "address": None,
            "phone": None,
            "email": None
        }

        # Find email
        email_pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
        email_match = re.search(email_pattern, text)
        if email_match:
            vendor_info["email"] = email_match.group(0)

        # Find phone
        phone_pattern = r'(?:\+?91[-.\s]?)?\(?(?:\d{3,4})\)?[-.\s]?(?:\d{3,4})[-.\s]?(?:\d{4,5})'
        phone_match = re.search(phone_pattern, text)
        if phone_match:
            vendor_info["phone"] = phone_match.group(0)

        # Find vendor name (usually at top of invoice)
        lines = text.split('\n')
        if lines:
            vendor_info["name"] = lines[0].strip()

        return vendor_info
