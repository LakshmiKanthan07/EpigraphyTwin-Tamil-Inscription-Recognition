import cv2
import numpy as np

class InscriptionPreprocessor:
    """
    Image enhancement and denoising pipeline for Ancient Tamil Inscriptions.
    Based on methodologies from Jayanthi & Maheswari (2024) and Yuadi et al. (2026).
    """
    def __init__(self):
        pass

    def apply_multi_method_denoising(self, image_path: str) -> np.ndarray:
        """
        Applies a combination of filtering techniques to enhance legibility
        against uneven stone backgrounds.
        """
        # 1. Read the image in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(f"Could not load image at {image_path}")

        # 2. Non-Local Means (NLM) Denoising
        # Highly effective for preserving textures while removing noise from stone surfaces
        denoised_nlm = cv2.fastNlMeansDenoising(img, None, h=10, templateWindowSize=7, searchWindowSize=21)

        # 3. Bilateral Filtering
        # Preserves edges (characters) while smoothing the background
        denoised_bilateral = cv2.bilateralFilter(denoised_nlm, d=9, sigmaColor=75, sigmaSpace=75)

        # 4. Adaptive Thresholding (Binarization)
        # Separates the engraved characters from the stone background
        binary_img = cv2.adaptiveThreshold(
            denoised_bilateral, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
            cv2.THRESH_BINARY_INV, 11, 2
        )

        # 5. Morphological Operations (Erosion/Dilation)
        # Helps connect broken character strokes often found in deteriorated inscriptions
        kernel = np.ones((3,3), np.uint8)
        morph_img = cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel)

        return morph_img

    def save_image(self, img_array: np.ndarray, output_path: str):
        """Saves the processed image to disk."""
        cv2.imwrite(output_path, img_array)

if __name__ == "__main__":
    # Example usage for testing
    print("Pre-processing module initialized.")
    print("Ready to process Tamil inscription images using Multi-Method Denoising.")
