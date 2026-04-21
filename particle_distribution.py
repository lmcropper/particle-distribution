"""
Particle Distribution Analyzer
Detects dark particles on lighter backgrounds in microscope images using blob detection.
Outputs diameter measurements to CSV and displays debug visualization.
"""

import cv2
import numpy as np
import os
import csv
from pathlib import Path
import argparse
import tkinter as tk
from tkinter import filedialog
import matplotlib.pyplot as plt

# ==================== TUNING PARAMETERS ====================

# Blob Detector Parameters
MIN_THRESHOLD = 0          # Minimum threshold for blob detection
MAX_THRESHOLD = 140         # Maximum threshold for blob detection
THRESHOLD_STEP = 10         # Threshold step size

# Particle size filters (in pixels)
MIN_PARTICLE_AREA = 100       # Minimum particle area in pixels
MAX_PARTICLE_AREA = 10000   # Maximum particle area in pixels

# Circularity filter (0-1, where 1 is perfect circle)
MIN_CIRCULARITY = 0.3       # Minimum circularity (0.1 = very loose)
FILTER_BY_CIRCULARITY = False  # Set to True to filter by circularity

# Convexity filter (0-1)
MIN_CONVEXITY = 0.5         # Minimum convexity
FILTER_BY_CONVEXITY = False  # Set to True to filter by convexity

# Inertia filter (measures elongation)
MIN_INERTIA_RATIO = 0.01    # Minimum inertia ratio (lower = more elongated OK)
FILTER_BY_INERTIA = False   # Set to True to filter by inertia

# Color detection
DETECT_DARK_BLOBS = True    # True for dark particles on light background

# Image Preprocessing (for handling varying background brightness)
PREPROCESS_METHOD = 'clahe'  # Options: None, 'equalize', 'clahe', 'normalize'
# 'equalize' = histogram equalization (global contrast)
# 'clahe' = Contrast Limited Adaptive Histogram Equalization (local contrast, recommended)
# 'normalize' = simple min-max normalization,
# None = no preprocessing

# CLAHE parameters (only used if PREPROCESS_METHOD = 'clahe')
CLAHE_CLIP_LIMIT = 0.6       # Contrast limiting (higher = more contrast)
CLAHE_TILE_GRID_SIZE = (8, 8)  # Size of grid for local histogram equalization

# Size Measurement Method
SIZE_METHOD = 'contour'      # Options: 'blob', 'contour'
# 'blob' = use SimpleBlobDetector size (faster but less accurate)
# 'contour' = measure actual particle boundaries (more accurate, recommended)

# Contour-based detection parameters (only used if SIZE_METHOD = 'contour')
BINARY_THRESHOLD = 150       # Threshold for binarization (0-255, lower = more sensitive to dark particles)
USE_ADAPTIVE_THRESHOLD = True  # Use adaptive thresholding instead of global
ADAPTIVE_BLOCK_SIZE = 21     # Block size for adaptive threshold (must be odd)
ADAPTIVE_C = 4               # Constant subtracted from adaptive threshold

# Diameter measurement type (for contour method)
DIAMETER_TYPE = 'max' # Options: 'max', 'min', 'equivalent'
# 'max' = major axis of fitted ellipse (longest extent across particle)
# 'min' = minor axis of fitted ellipse (shortest extent across particle)  
# 'equivalent' = diameter of circle with same area as particle

DEBUG =  True

# Debug visualization
DEBUG_WINDOW_WIDTH = 1600   # Width of debug display window
SHOW_DEBUG_WINDOW = DEBUG    # Set to False to skip visualization
SHOW_PREPROCESSED = DEBUG    # Show preprocessed image alongside detection results
WAIT_TIME_MS = 500          # Time to display each image (ms), ignored if PAUSE_FOR_INSPECTION is True
PAUSE_FOR_INSPECTION = DEBUG  # Set to True to pause after each image until a key is pressed

# Output
OUTPUT_FILENAME = "particle_diameters_min_diameter.csv"  # Output CSV filename

# Scaling and Analysis
PIXELS_PER_METER = 14925333  # Conversion factor: pixels per meter (e.g., 1000000 means 1 pixel = 1 µm)
GENERATE_HISTOGRAM = True    # Set to True to generate histogram plot
HISTOGRAM_BINS = 50          # Number of bins in histogram
HISTOGRAM_FILENAME = "particle_diameter_min_diameter_histogram.png"  # Histogram output filename

# ===========================================================


def setup_blob_detector():
    """Configure and create SimpleBlobDetector with tuning parameters."""
    params = cv2.SimpleBlobDetector_Params()
    
    # Threshold parameters
    params.minThreshold = MIN_THRESHOLD
    params.maxThreshold = MAX_THRESHOLD
    params.thresholdStep = THRESHOLD_STEP
    
    # Filter by area
    params.filterByArea = True
    params.minArea = MIN_PARTICLE_AREA
    params.maxArea = MAX_PARTICLE_AREA
    
    # Filter by circularity
    params.filterByCircularity = FILTER_BY_CIRCULARITY
    params.minCircularity = MIN_CIRCULARITY
    
    # Filter by convexity
    params.filterByConvexity = FILTER_BY_CONVEXITY
    params.minConvexity = MIN_CONVEXITY
    
    # Filter by inertia
    params.filterByInertia = FILTER_BY_INERTIA
    params.minInertiaRatio = MIN_INERTIA_RATIO
    
    # Color detection
    params.filterByColor = True
    params.blobColor = 0 if DETECT_DARK_BLOBS else 255
    
    # Create detector
    detector = cv2.SimpleBlobDetector_create(params)
    return detector


def calculate_blob_diameter(keypoint):
    """
    Calculate maximum diameter of a blob.
    SimpleBlobDetector returns size as diameter.
    """
    return keypoint.size


def calculate_contour_diameter(contour, method='equivalent'):
    """
    Calculate diameter from contour using specified method.
    
    Args:
        contour: OpenCV contour
        method: 'max', 'min', or 'equivalent'
    Returns:
        Diameter in pixels
    """
    if method == 'equivalent':
        # Equivalent circle diameter (diameter of circle with same area)
        area = cv2.contourArea(contour)
        if area <= 0:
            return 0
        diameter = 2 * np.sqrt(area / np.pi)
        return diameter
    
    elif method == 'max' or method == 'min':
        # Use fitted ellipse to get major and minor axes
        # This is more accurate than computing Feret diameters manually
        if len(contour) < 5:
            # Need at least 5 points to fit an ellipse
            area = cv2.contourArea(contour)
            if area <= 0:
                return 0
            return 2 * np.sqrt(area / np.pi)
        
        try:
            ellipse = cv2.fitEllipse(contour)
            center, (width, height), angle = ellipse
            
            # Ensure we correctly identify major and minor axes
            major_axis = max(width, height)
            minor_axis = min(width, height)
            
            if method == 'max':
                # Major axis is the longest extent
                return major_axis
            elif method == 'min':
                # Minor axis is the shortest extent
                return minor_axis
        except:
            # Fallback to area-based diameter if ellipse fitting fails
            area = cv2.contourArea(contour)
            if area <= 0:
                return 0
            return 2 * np.sqrt(area / np.pi)
    
    else:
        # Default to equivalent
        area = cv2.contourArea(contour)
        if area <= 0:
            return 0
        return 2 * np.sqrt(area / np.pi)


def detect_particles_contour(processed, area_min, area_max):
    """
    Detect particles using contour-based method.
    More accurate for measuring actual particle sizes.
    
    Args:
        processed: Preprocessed grayscale image
        area_min: Minimum particle area in pixels
        area_max: Maximum particle area in pixels
    Returns:
        List of contours
    """
    # Binarize image
    if USE_ADAPTIVE_THRESHOLD:
        # Adaptive threshold - better for uneven illumination
        binary = cv2.adaptiveThreshold(
            processed, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV if DETECT_DARK_BLOBS else cv2.THRESH_BINARY,
            ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C
        )
    else:
        # Global threshold
        if DETECT_DARK_BLOBS:
            _, binary = cv2.threshold(processed, BINARY_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
        else:
            _, binary = cv2.threshold(processed, BINARY_THRESHOLD, 255, cv2.THRESH_BINARY)
    
    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Filter by area
    filtered_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area_min <= area <= area_max:
            filtered_contours.append(contour)
    
    return filtered_contours


def preprocess_image(gray):
    """
    Apply preprocessing to normalize image brightness and enhance contrast.
    Helps handle images with varying background brightness.
    
    Args:
        gray: Grayscale image
    Returns:
        Preprocessed grayscale image
    """
    if PREPROCESS_METHOD is None or PREPROCESS_METHOD.lower() == 'none':
        return gray
    
    method = PREPROCESS_METHOD.lower()
    
    if method == 'equalize':
        # Global histogram equalization
        return cv2.equalizeHist(gray)
    
    elif method == 'clahe':
        # Contrast Limited Adaptive Histogram Equalization
        clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, 
                                tileGridSize=CLAHE_TILE_GRID_SIZE)
        return clahe.apply(gray)
    
    elif method == 'normalize':
        # Simple min-max normalization to [0, 255]
        return cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    
    else:
        print(f"Warning: Unknown preprocessing method '{PREPROCESS_METHOD}'. Using original image.")
        return gray


def process_image(image_path, detector):
    """
    Process a single image to detect particles and calculate diameters.
    
    Returns:
        List of tuples: (filename, particle_id, diameter)
        Debug image with highlighted blobs (if SHOW_DEBUG_WINDOW is True)
    """
    # Read image
    img = cv2.imread(str(image_path))
    if img is None:
        print(f"Warning: Could not read image {image_path}")
        return [], None
    
    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Apply preprocessing to handle varying backgrounds
    processed = preprocess_image(gray)
    
    # Prepare results
    results = []
    filename = os.path.basename(image_path)
    
    # Choose detection method
    if SIZE_METHOD == 'contour':
        # Contour-based detection
        contours = detect_particles_contour(processed, MIN_PARTICLE_AREA, MAX_PARTICLE_AREA)
        
        for idx, contour in enumerate(contours):
            diameter = calculate_contour_diameter(contour, DIAMETER_TYPE)
            results.append((filename, idx + 1, diameter, contour))
    
    else:
        # Blob-based detection (original method)
        keypoints = detector.detect(processed)
        
        for idx, kp in enumerate(keypoints):
            diameter = calculate_blob_diameter(kp)
            results.append((filename, idx + 1, diameter, kp))
    
    # Create debug image if needed
    debug_img = None
    if SHOW_DEBUG_WINDOW:
        debug_img = img.copy()
        
        # Draw detections based on method
        if SIZE_METHOD == 'contour':
            # Draw contours
            for _, _, diameter, contour in results:
                # Draw contour
                cv2.drawContours(debug_img, [contour], -1, (0, 255, 0), 6)
                
                # Draw center point
                M = cv2.moments(contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    cv2.circle(debug_img, (cx, cy), 8, (0, 0, 255), -1)
        else:
            # Draw keypoints (blob method)
            for _, _, diameter, kp in results:
                x, y = int(kp.pt[0]), int(kp.pt[1])
                radius = int(kp.size / 2)
                
                # Draw circle around particle
                cv2.circle(debug_img, (x, y), radius, (0, 255, 0), 6)
                # Draw center point
                cv2.circle(debug_img, (x, y), 8, (0, 0, 255), -1)
        
        # Add text with particle count
        text = f"Particles detected: {len(results)}"
        cv2.putText(debug_img, text, (10, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 255, 0), 8)
        
        # Optionally create side-by-side view with preprocessed image
        if SHOW_PREPROCESSED and PREPROCESS_METHOD:
            # Convert preprocessed grayscale to BGR for concatenation
            processed_bgr = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)
            
            # Add labels
            cv2.putText(processed_bgr, "Preprocessed", (10, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 4, (255, 255, 255), 8)
            cv2.putText(debug_img, "Detections", (10, 200),
                       cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 255, 0), 8)
            
            # Concatenate images side by side
            debug_img = np.hstack([processed_bgr, debug_img])
    
    # Extract just filename, id, diameter for return (remove contour/keypoint objects)
    results_clean = [(fname, pid, diam) for fname, pid, diam, _ in results]
    
    return results_clean, debug_img


def resize_for_display(img, max_width=DEBUG_WINDOW_WIDTH):
    """Resize image to fit display window while maintaining aspect ratio."""
    height, width = img.shape[:2]
    if width > max_width:
        scale = max_width / width
        new_width = max_width
        new_height = int(height * scale)
        return cv2.resize(img, (new_width, new_height))
    return img


def process_folder(folder_path, output_csv_path):
    """
    Process all images in a folder and save results to CSV.
    """
    # Create outputs folder if it doesn't exist
    outputs_dir = os.path.dirname(output_csv_path)
    os.makedirs(outputs_dir, exist_ok=True)
    
    # Setup blob detector
    detector = setup_blob_detector()
    
    # Find all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    folder = Path(folder_path)
    image_files = [f for f in folder.iterdir() 
                   if f.suffix.lower() in image_extensions]
    
    if not image_files:
        print(f"No image files found in {folder_path}")
        return
    
    print(f"Found {len(image_files)} images to process")
    
    # Process all images
    all_results = []
    
    for img_path in sorted(image_files):
        print(f"Processing: {img_path.name}")
        results, debug_img = process_image(img_path, detector)
        all_results.extend(results)
        
        # Display debug window
        if SHOW_DEBUG_WINDOW and debug_img is not None:
            display_img = resize_for_display(debug_img)
            cv2.imshow('Particle Detection', display_img)
            # Wait for keypress if PAUSE_FOR_INSPECTION is enabled, otherwise use WAIT_TIME_MS
            wait_time = 0 if PAUSE_FOR_INSPECTION else WAIT_TIME_MS
            key = cv2.waitKey(wait_time)
            if key == 27:  # ESC key to skip remaining images
                print("Visualization stopped by user")
                break
    
    # Close debug window
    if SHOW_DEBUG_WINDOW:
        cv2.destroyAllWindows()
    
    # Convert results to include micrometer measurements
    results_with_scale = []
    diameters_microns = []
    
    for filename, particle_id, diameter_pixels in all_results:
        diameter_microns = diameter_pixels * (1e6 / PIXELS_PER_METER)
        results_with_scale.append((filename, particle_id, diameter_pixels, diameter_microns))
        diameters_microns.append(diameter_microns)
    
    # Write results to CSV
    with open(output_csv_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Filename', 'Particle_ID', 'Diameter_pixels', 'Diameter_microns'])
        writer.writerows(results_with_scale)
    
    print(f"\nProcessing complete!")
    print(f"Total particles detected: {len(all_results)}")
    print(f"Results saved to: {output_csv_path}")
    
    # Generate histogram if requested
    if GENERATE_HISTOGRAM and diameters_microns:
        histogram_path = os.path.join(os.path.dirname(output_csv_path), HISTOGRAM_FILENAME)
        generate_histogram(diameters_microns, histogram_path)


def generate_histogram(diameters_microns, output_path):
    """
    Generate and save histogram of particle diameters.
    
    Args:
        diameters_microns: List of particle diameters in micrometers
        output_path: Path where histogram image will be saved
    """
    if not diameters_microns:
        print("No particles detected, skipping histogram generation")
        return
    
    plt.figure(figsize=(10, 6))
    
    # Create histogram
    n, bins, patches = plt.hist(diameters_microns, bins=HISTOGRAM_BINS, 
                                 edgecolor='black', alpha=0.7, color='steelblue')
    
    # Calculate statistics
    mean_diameter = np.mean(diameters_microns)
    median_diameter = np.median(diameters_microns)
    std_diameter = np.std(diameters_microns)
    
    # Add labels and title
    plt.xlabel('Particle Diameter (µm)', fontsize=12, fontweight='bold')
    plt.ylabel('Frequency', fontsize=12, fontweight='bold')
    plt.title('Particle Diameter Distribution', fontsize=14, fontweight='bold')
    plt.grid(axis='y', alpha=0.3, linestyle='--')
    
    # Add statistics text box
    stats_text = f'Total Particles: {len(diameters_microns)}\n'
    stats_text += f'Mean: {mean_diameter:.2f} µm\n'
    stats_text += f'Median: {median_diameter:.2f} µm\n'
    stats_text += f'Std Dev: {std_diameter:.2f} µm\n'
    stats_text += f'Min: {min(diameters_microns):.2f} µm\n'
    stats_text += f'Max: {max(diameters_microns):.2f} µm'
    
    plt.text(0.98, 0.97, stats_text, transform=plt.gca().transAxes,
             fontsize=10, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Histogram saved to: {output_path}")
    print(f"\nStatistics:")
    print(f"  Mean diameter: {mean_diameter:.2f} µm")
    print(f"  Median diameter: {median_diameter:.2f} µm")
    print(f"  Std deviation: {std_diameter:.2f} µm")
    print(f"  Range: {min(diameters_microns):.2f} - {max(diameters_microns):.2f} µm")


def select_folder_gui():
    """Open GUI dialog to select folder containing images."""
    root = tk.Tk()
    root.withdraw()  # Hide the main window
    root.attributes('-topmost', True)  # Bring dialog to front
    
    folder_path = filedialog.askdirectory(
        title='Select Folder Containing Microscope Images')
    
    root.destroy()
    return folder_path


def main():
    """Main entry point for the script."""
    parser = argparse.ArgumentParser(
        description='Detect and measure particles in microscope images')
    parser.add_argument('folder', type=str, nargs='?',
                       help='Path to folder containing images (optional, GUI will open if not provided)')
    parser.add_argument('-o', '--output', type=str, default=OUTPUT_FILENAME,
                       help=f'Output CSV filename (default: {OUTPUT_FILENAME})')
    
    args = parser.parse_args()
    
    # Get folder path from command line or GUI
    if args.folder:
        folder_path = args.folder
    else:
        print("Opening folder selection dialog...")
        folder_path = select_folder_gui()
        
        if not folder_path:
            print("No folder selected. Exiting.")
            return
    
    # Validate folder exists
    if not os.path.isdir(folder_path):
        print(f"Error: Folder not found: {folder_path}")
        return
    
    print(f"Selected folder: {folder_path}")
    
    # Create and use outputs folder
    outputs_folder = os.path.join(folder_path, 'outputs')
    output_filename = args.output
    output_path = os.path.join(outputs_folder, output_filename)
    process_folder(folder_path, output_path)


if __name__ == "__main__":
    main()
