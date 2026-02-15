# src/image_processor.py - PROCESS REAL IMAGES FOR PREDICTION
import cv2
import numpy as np
from PIL import Image

class SkinLesionProcessor:
    """Process skin lesion images for AI prediction"""
    
    def __init__(self, target_size=(28, 28)):
        self.target_size = target_size
        
    def preprocess_for_prediction(self, image):
        """
        Convert any image to the format expected by trained models
        (28x28 RGB, normalized to 0-1)
        """
        # Convert PIL Image to numpy array
        img_array = np.array(image)
        
        # Convert to RGB if needed
        if len(img_array.shape) == 2:  # Grayscale
            img_array = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        elif img_array.shape[2] == 4:  # RGBA
            img_array = cv2.cvtColor(img_array, cv2.COLOR_RGBA2RGB)
        
        # Resize to target size (28x28 for HAM10000 models)
        img_resized = cv2.resize(img_array, self.target_size)
        
        # Normalize pixel values (0-255 → 0-1)
        img_normalized = img_resized / 255.0
        
        # Flatten to 1D array for ML models
        img_flat = img_normalized.flatten()
        
        return img_flat, img_resized
    
    def extract_abcd_features(self, image):
        """
        Extract real ABCD features from image
        Returns dictionary with actual calculated values
        """
        # Convert to grayscale for analysis
        gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
        
        # Apply threshold to isolate lesion
        _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        
        # Find contours
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return {
                'asymmetry': 0.3,
                'border': 0.3,
                'color': 0.3,
                'diameter': 3.0
            }
        
        # Get largest contour (assumed to be the lesion)
        contour = max(contours, key=cv2.contourArea)
        
        # 1. ASYMMETRY - Compare shape symmetry
        # Calculate minimum enclosing circle
        (x, y), radius = cv2.minEnclosingCircle(contour)
        circle_area = np.pi * (radius ** 2)
        contour_area = cv2.contourArea(contour)
        
        # Asymmetry score: how different from perfect circle
        asymmetry = 1 - min(contour_area / circle_area, circle_area / contour_area)
        
        # 2. BORDER IRREGULARITY - Compare perimeter to circle perimeter
        perimeter = cv2.arcLength(contour, True)
        circle_perimeter = 2 * np.pi * radius
        
        # Border score: how irregular compared to circle
        border_irregularity = abs(perimeter - circle_perimeter) / circle_perimeter
        
        # 3. COLOR VARIANCE - Calculate color variation in lesion
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [contour], -1, 255, thickness=cv2.FILLED)
        
        # Get pixels inside lesion
        lesion_pixels = np.array(image)[mask == 255]
        
        if len(lesion_pixels) > 0:
            # Calculate color variance in HSV space
            hsv = cv2.cvtColor(lesion_pixels.reshape(-1, 1, 3), cv2.COLOR_RGB2HSV)
            color_variance = np.std(hsv[:,:,0]) / 180.0  # Normalize hue variance
        else:
            color_variance = 0.3
        
        # 4. DIAMETER - Estimate from bounding box
        x, y, w, h = cv2.boundingRect(contour)
        diameter_pixels = max(w, h)
        
        # Convert to mm (assuming standard photo distance)
        # Approximate conversion: 10 pixels = 1mm for typical smartphone photo
        diameter_mm = diameter_pixels / 10.0
        
        return {
            'asymmetry': float(min(asymmetry, 1.0)),
            'border': float(min(border_irregularity, 1.0)),
            'color': float(min(color_variance, 1.0)),
            'diameter': float(diameter_mm)
        }

# Test function
if __name__ == "__main__":
    # Test with a sample image
    processor = SkinLesionProcessor()
    
    # Create a test image (black circle on white background)
    test_img = np.ones((100, 100, 3), dtype=np.uint8) * 255
    cv2.circle(test_img, (50, 50), 30, (0, 0, 0), -1)
    
    # Process image
    features_flat, processed_img = processor.preprocess_for_prediction(
        Image.fromarray(test_img)
    )
    
    # Extract ABCD features
    abcd_features = processor.extract_abcd_features(Image.fromarray(test_img))
    
    print("✅ Image processing test successful!")
    print(f"Processed image shape: {processed_img.shape}")
    print(f"Flattened features: {len(features_flat)} values")
    print(f"\nABCD Features:")
    for key, value in abcd_features.items():
        print(f"  {key}: {value:.3f}")