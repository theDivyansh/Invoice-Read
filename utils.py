import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
import logging
from datetime import datetime
from config import settings
import mimetypes

logger = logging.getLogger(__name__)


class FileManager:
    """Manage file operations"""

    @staticmethod
    def ensure_upload_dir():
        """Ensure upload directory exists"""
        Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)

    @staticmethod
    def validate_file(filename: str, file_size: int) -> Tuple[bool, str]:
        """Validate file before upload"""
        # Check file extension
        file_ext = Path(filename).suffix.lstrip('.').lower()
        if file_ext not in settings.ALLOWED_FILE_TYPES:
            return False, f"File type '.{file_ext}' not allowed. Allowed types: {settings.ALLOWED_FILE_TYPES}"

        # Check file size
        if file_size > settings.MAX_FILE_SIZE:
            return False, f"File size {file_size} exceeds maximum {settings.MAX_FILE_SIZE}"

        return True, "File is valid"

    @staticmethod
    def save_uploaded_file(file_content: bytes, original_filename: str) -> Tuple[str, str]:
        """
        Save uploaded file
        Returns: (saved_filename, file_path)
        """
        FileManager.ensure_upload_dir()

        # Generate unique filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        file_ext = Path(original_filename).suffix
        unique_filename = f"{timestamp}_{Path(original_filename).stem}{file_ext}"
        
        file_path = os.path.join(settings.UPLOAD_DIR, unique_filename)

        # Save file
        with open(file_path, 'wb') as f:
            f.write(file_content)

        logger.info(f"File saved: {file_path}")
        return unique_filename, file_path

    @staticmethod
    def delete_file(file_path: str) -> bool:
        """Delete a file"""
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
                logger.info(f"File deleted: {file_path}")
                return True
            return False
        except Exception as e:
            logger.error(f"Error deleting file {file_path}: {e}")
            return False

    @staticmethod
    def get_file_size(file_path: str) -> int:
        """Get file size in bytes"""
        try:
            return os.path.getsize(file_path)
        except Exception as e:
            logger.error(f"Error getting file size: {e}")
            return 0

    @staticmethod
    def get_mime_type(filename: str) -> str:
        """Get MIME type of file"""
        mime_type, _ = mimetypes.guess_type(filename)
        return mime_type or "application/octet-stream"


class PDFProcessor:
    """Handle PDF processing"""

    @staticmethod
    def is_pdf(file_path: str) -> bool:
        """Check if file is PDF"""
        return file_path.lower().endswith('.pdf')

    @staticmethod
    def pdf_to_images(pdf_path: str, dpi: int = 200) -> List[str]:
        """
        Convert PDF to images
        Returns: List of image file paths
        """
        try:
            from pdf2image import convert_from_path
            import tempfile

            logger.info(f"Converting PDF to images: {pdf_path}")

            images = convert_from_path(pdf_path, dpi=dpi, first_page=1, 
                                      last_page=settings.PDF_MAX_PAGES)

            if len(images) > settings.PDF_MAX_PAGES:
                logger.warning(f"PDF has {len(images)} pages, limiting to {settings.PDF_MAX_PAGES}")
                images = images[:settings.PDF_MAX_PAGES]

            image_paths = []
            for idx, image in enumerate(images):
                # Save as temporary image
                temp_dir = os.path.join(settings.UPLOAD_DIR, "temp")
                Path(temp_dir).mkdir(parents=True, exist_ok=True)
                
                image_filename = f"page_{idx + 1}.jpg"
                image_path = os.path.join(temp_dir, image_filename)
                image.save(image_path, 'JPEG')
                image_paths.append(image_path)

            logger.info(f"PDF converted to {len(image_paths)} images")
            return image_paths

        except ImportError:
            logger.error("pdf2image not installed. Install with: pip install pdf2image")
            raise
        except Exception as e:
            logger.error(f"Error converting PDF to images: {e}")
            raise

    @staticmethod
    def get_pdf_page_count(pdf_path: str) -> int:
        """Get number of pages in PDF"""
        try:
            from pdf2image import convert_from_path
            images = convert_from_path(pdf_path, first_page=1, last_page=1)
            return len(images)
        except Exception as e:
            logger.error(f"Error getting PDF page count: {e}")
            return 0

    @staticmethod
    def cleanup_temp_images(image_paths: List[str]):
        """Clean up temporary image files"""
        for image_path in image_paths:
            try:
                if os.path.exists(image_path):
                    os.remove(image_path)
                    logger.debug(f"Temporary image deleted: {image_path}")
            except Exception as e:
                logger.warning(f"Error deleting temporary image {image_path}: {e}")


class ImageProcessor:
    """Process image files"""

    @staticmethod
    def is_image(file_path: str) -> bool:
        """Check if file is an image"""
        image_extensions = ['.jpg', '.jpeg', '.png', '.tiff', '.bmp', '.gif']
        return any(file_path.lower().endswith(ext) for ext in image_extensions)

    @staticmethod
    def convert_to_jpg(image_path: str) -> str:
        """Convert image to JPG format"""
        try:
            from PIL import Image

            image = Image.open(image_path)
            
            # Convert RGBA to RGB
            if image.mode in ('RGBA', 'LA', 'P'):
                rgb_image = Image.new('RGB', image.size, (255, 255, 255))
                rgb_image.paste(image, mask=image.split()[-1] if image.mode == 'RGBA' else None)
                image = rgb_image

            # Save as JPG
            jpg_path = image_path.rsplit('.', 1)[0] + '.jpg'
            image.save(jpg_path, 'JPEG', quality=95)

            logger.info(f"Image converted to JPG: {jpg_path}")
            return jpg_path

        except Exception as e:
            logger.error(f"Error converting image to JPG: {e}")
            return image_path


class UploadedFileProcessor:
    """Process uploaded files (PDF or Image)"""

    @staticmethod
    def process_file(file_path: str) -> Tuple[List[str], str]:
        """
        Process uploaded file (PDF or Image)
        Returns: (list of image paths, document_type)
        """
        if PDFProcessor.is_pdf(file_path):
            image_paths = PDFProcessor.pdf_to_images(file_path)
            return image_paths, "pdf"
        elif ImageProcessor.is_image(file_path):
            # Convert to JPG if needed
            jpg_path = ImageProcessor.convert_to_jpg(file_path)
            return [jpg_path], "image"
        else:
            raise ValueError(f"Unsupported file type: {file_path}")

    @staticmethod
    def get_document_type(file_path: str) -> str:
        """Get document type"""
        if PDFProcessor.is_pdf(file_path):
            return "pdf"
        elif ImageProcessor.is_image(file_path):
            return "image"
        else:
            return "unknown"
