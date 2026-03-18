"""Privacy utility functions for masking personal/location data from video frames.

Functions:
  - strip_metadata: removes EXIF and other metadata from images
  - blur_background: applies Gaussian blur to background (keeping face region clear)
  - apply_privacy_filter: combines metadata strip and optional bg blur
"""

import cv2
import numpy as np
from PIL import Image
import io


def strip_metadata(image_cv2):
    """Remove EXIF and metadata from a CV2 image by re-encoding.
    
    Args:
        image_cv2: numpy array (BGR format, as from cv2.imread or frame)
    
    Returns:
        image_cv2: same format, metadata removed
    """
    # encode to JPEG without metadata (PIL strips it by default)
    pil_img = Image.fromarray(cv2.cvtColor(image_cv2, cv2.COLOR_BGR2RGB))
    buffer = io.BytesIO()
    pil_img.save(buffer, format='JPEG')
    buffer.seek(0)
    pil_reloaded = Image.open(buffer)
    
    # convert back to cv2 format
    return cv2.cvtColor(np.array(pil_reloaded), cv2.COLOR_RGB2BGR)


def blur_background(image_cv2, face_boxes):
    """Apply Gaussian blur to image background, preserving face regions.
    
    Args:
        image_cv2: numpy array (BGR format)
        face_boxes: list of (x, y, w, h) tuples from face detection
    
    Returns:
        image_cv2: same dimensions, background blurred
    """
    blurred = cv2.GaussianBlur(image_cv2, (25, 25), 0)
    result = blurred.copy()
    
    # restore original face regions (not blurred)
    for (x, y, w, h) in face_boxes:
        result[y:y+h, x:x+w] = image_cv2[y:y+h, x:x+w]
    
    return result


def apply_privacy_filter(image_cv2, face_boxes, blur_bg=True):
    """Apply privacy transformations: metadata strip and optional background blur.
    
    Args:
        image_cv2: numpy array (BGR format)
        face_boxes: list of (x, y, w, h) tuples from face detection
        blur_bg: if True, apply background blur around faces
    
    Returns:
        image_cv2: privacy-filtered image
    """
    # always strip metadata
    result = strip_metadata(image_cv2)
    
    # optionally blur background
    if blur_bg and len(face_boxes) > 0:
        result = blur_background(result, face_boxes)
    
    return result
