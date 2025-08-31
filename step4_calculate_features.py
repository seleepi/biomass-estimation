import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
import rasterio
import warnings
import os
import datetime
import time
import gc
import glob

warnings.filterwarnings('ignore')

# =============================================================================
# Step 4: Extract Features from Neighborhood (Calculate Features from the Neighborhood)
# 🎯 Extract all features using neighborhoods defined in Step 3!
# ✨ Update: Support for multiple AOIs, compatible with new file names
# =============================================================================

print("🎯 Step 4: Extract features from defined neighborhoods (updated version)")
print("💡 Using square neighborhoods defined in Step 3!")


def calculate_rgb_vegetation_indices(red, green, blue):
    """
    Calculate RGB-based vegetation indices (without NIR)

    🌿 Meaning of each vegetation index:
    - RGBVI: Vegetation index emphasizing green
    - GLI: Emphasizes green leaves
    - VARI: Vegetation index resistant to atmospheric effects
    - NGRDI: Simplest vegetation index (RGB version of NDVI)
    """

    def safe_divide(a, b, default_value=0):
        """Safe division (prevent division by zero)"""
        with np.errstate(divide='ignore', invalid='ignore'):
            result = np.where(b != 0, a / b, default_value)
            return result

    indices = {}

    # 1. RGBVI (RGB Vegetation Index)
    # Formula: (Green² - Red×Blue) / (Green² + Red×Blue)
    numerator = (green * green) - (red * blue)
    denominator = (green * green) + (red * blue)
    indices['rgbvi'] = safe_divide(numerator, denominator)

    # 2. GLI (Green Leaf Index)
    # Formula: (2×Green - Red - Blue) / (2×Green + Red + Blue)
    numerator = (2 * green) - red - blue
    denominator = (2 * green) + red + blue
    indices['gli'] = safe_divide(numerator, denominator)

    # 3. VARI (Visible Atmospherically Resistant Index)
    # Formula: (Green - Red) / (Green + Red - Blue)
    numerator = green - red
    denominator = green + red - blue
    indices['vari'] = safe_divide(numerator, denominator)

    # 4. NGRDI (Normalized Green Red Difference Index)
    # Formula: (Green - Red) / (Green + Red)
    numerator = green - red
    denominator = green + red
    indices['ngrdi'] = safe_divide(numerator, denominator)

    return indices


def extract_advanced_texture_features(neighborhood_data, band_name):
    """
    Extract advanced texture features (GLCM + LBP)

    🔍 GLCM (Gray Level Co-occurrence Matrix):
    - Contrast: Contrast (higher values indicate sharper boundaries)
    - Homogeneity: Homogeneity (higher values indicate uniform texture)
    - Energy: Energy (higher values indicate repetitive patterns)
    - Correlation: Correlation (linear dependency between pixels)

    🔍 LBP (Local Binary Pattern):
    - Uniformity: Uniformity (degree of dominance of specific patterns)
    - Entropy: Entropy (pattern complexity)

    Args:
        neighborhood_data: Pixel values in neighborhood region (2D array)
        band_name: Band name (e.g., 'red', 'green', 'blue')

    Returns:
        dict: Texture features
    """

    texture_features = {}

    # 1. Extended GLCM features
    glcm_features = extract_advanced_texture_features_glcm(
        neighborhood_data, band_name
    )
    texture_features.update(glcm_features)

    # 2. Extended LBP features
    lbp_features = extract_advanced_texture_features_lbp(
        neighborhood_data, band_name
    )
    texture_features.update(lbp_features)

    return texture_features


def extract_advanced_texture_features_glcm(neighborhood_data, band_name):
    """
    🚀 Extended GLCM texture feature extraction (various distances and angles)

    GLCM parameters:
    - Distance: [1, 2, 5] - 3 distances (detailed → macroscopic)
    - Angle: [0, 45, 90, 135] - 4 angles (horizontal, diagonal, vertical)
    - Total 12 combinations × 4 features = 48 GLCM features

    Args:
        neighborhood_data: Pixel values (2D array)
        band_name: Band name (e.g., 'red', 'green', 'blue')

    Returns:
        dict: Extended texture features
    """

    texture_features = {}

    try:
        # Handle small regions (return default values)
        if neighborhood_data.shape[0] < 7 or neighborhood_data.shape[1] < 7:
            print(f"   ⚠️ {band_name} band: Region too small ({neighborhood_data.shape}) - using default values")
            return create_default_glcm_features(band_name)

        # 1. Data preprocessing (0-255 normalization)
        min_val, max_val = neighborhood_data.min(), neighborhood_data.max()
        if max_val > min_val:
            normalized = ((neighborhood_data - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(neighborhood_data, dtype=np.uint8)

        # 2. 🎯 Extended GLCM calculation (various distances and angles)
        distances = [1, 2, 5]  # 3 distances
        angles_deg = [0, 45, 90, 135]  # 4 angles (degrees)
        angles_rad = [np.radians(angle) for angle in angles_deg]  # Convert to radians

        # print(f"   🔍 {band_name} band GLCM calculation:")
        # print(f"      Distances: {distances}")
        # print(f"      Angles: {angles_deg} degrees")

        # Calculate GLCM for each distance-angle combination
        for distance in distances:
            for angle_deg, angle_rad in zip(angles_deg, angles_rad):

                try:
                    # Calculate GLCM matrix
                    glcm = graycomatrix(
                        normalized,
                        distances=[distance],
                        angles=[angle_rad],  # Pass in radians
                        levels=256,
                        symmetric=True,
                        normed=True
                    )

                    # Calculate 4 GLCM features
                    glcm_properties = {
                        'contrast': float(graycoprops(glcm, 'contrast')[0, 0]),
                        'homogeneity': float(graycoprops(glcm, 'homogeneity')[0, 0]),
                        'energy': float(graycoprops(glcm, 'energy')[0, 0]),
                        'correlation': float(graycoprops(glcm, 'correlation')[0, 0])
                    }

                    # Generate column names: glcm_[feature_name]_[distance]_[angle]
                    for prop_name, prop_value in glcm_properties.items():
                        column_name = f'{band_name}_glcm_{prop_name}_{distance}_{angle_deg}'
                        texture_features[column_name] = prop_value

                    # print(f"      ✅ Distance={distance}, Angle={angle_deg}° completed")

                except Exception as e:
                    print(f"      ❌ Distance={distance}, Angle={angle_deg}° failed: {str(e)}")
                    # Use default values on failure
                    for prop_name in ['contrast', 'homogeneity', 'energy', 'correlation']:
                        column_name = f'{band_name}_glcm_{prop_name}_{distance}_{angle_deg}'
                        texture_features[column_name] = get_default_glcm_value(prop_name)

        # print(f"   ✅ {band_name} band GLCM completed: {len(texture_features)} features generated")

    except Exception as e:
        print(f"   ❌ {band_name} band GLCM total failure: {str(e)}")
        # Use default values for all combinations on total failure
        texture_features = create_default_glcm_features(band_name)

    return texture_features


def create_default_glcm_features(band_name):
    """
    Generate default values when GLCM calculation fails
    """
    distances = [1, 2, 5]
    angles = [0, 45, 90, 135]
    properties = ['contrast', 'homogeneity', 'energy', 'correlation']

    default_features = {}

    for distance in distances:
        for angle in angles:
            for prop_name in properties:
                column_name = f'{band_name}_glcm_{prop_name}_{distance}_{angle}'
                default_features[column_name] = get_default_glcm_value(prop_name)

    return default_features


def get_default_glcm_value(property_name):
    """
    Return appropriate default value for each GLCM feature
    """
    defaults = {
        'contrast': 0.0,  # No contrast
        'homogeneity': 1.0,  # Complete homogeneity
        'energy': 1.0,  # Maximum energy
        'correlation': 0.0  # No correlation
    }
    return defaults.get(property_name, 0.0)


def analyze_glcm_features(features_dict, band_name):
    """
    🔍 Analyze and display generated GLCM features
    """
    print(f"\n📊 {band_name.upper()} band GLCM feature analysis:")

    # Number of features by distance
    distances = [1, 2, 5]
    angles = [0, 45, 90, 135]

    print(f"   🎯 Expected feature count: {len(distances)} × {len(angles)} × 4 = {len(distances) * len(angles) * 4}")

    # Actually generated features
    glcm_features = [key for key in features_dict.keys() if 'glcm' in key and band_name in key]
    print(f"   ✅ Actually generated feature count: {len(glcm_features)}")

    # Analysis by distance
    for distance in distances:
        distance_features = [f for f in glcm_features if f'_{distance}_' in f]
        print(f"   📏 Distance {distance}: {len(distance_features)} features")

    # Analysis by angle
    for angle in angles:
        angle_features = [f for f in glcm_features if f'_{angle}' in f]
        print(f"   📐 Angle {angle}°: {len(angle_features)} features")

    # Display some example feature values
    print(f"\n   📋 Some example feature values:")
    example_features = glcm_features[:6]  # First 6 only
    for feature_name in example_features:
        value = features_dict[feature_name]
        print(f"      {feature_name}: {value:.4f}")


def extract_advanced_texture_features_lbp(neighborhood_data, band_name):
    """
    🚀 Extended LBP texture feature extraction (various radius and neighbor point counts)

    LBP parameters:
    - Radius: [1, 2, 5, 10] - 4 radii (detailed → macroscopic)
    - Points: [5, 8, 10] - 3 neighbor point counts (fast → precise)
    - Total 12 combinations × 4 features = 48 LBP features

    Args:
        neighborhood_data: Pixel values (2D array)
        band_name: Band name (e.g., 'red', 'green', 'blue')

    Returns:
        dict: Extended LBP texture features
    """

    lbp_features = {}

    try:
        height, width = neighborhood_data.shape
        # 1. Skip
        # 2. Data preprocessing (0-255 normalization)
        min_val, max_val = neighborhood_data.min(), neighborhood_data.max()
        if max_val > min_val:
            normalized = ((neighborhood_data - min_val) / (max_val - min_val) * 255).astype(np.uint8)
        else:
            normalized = np.zeros_like(neighborhood_data, dtype=np.uint8)

        # 3. 🎯 Extended LBP calculation (various radius and neighbor point counts)
        radiuses = [1, 2, 5, 10]  # 4 radii
        points_list = [5, 8, 10]  # 3 neighbor point counts

        # print(f"   🔍 {band_name} band LBP calculation (size: {height}×{width}):")
        # print(f"      Radius: {radiuses}")
        # print(f"      Neighbors: {points_list}")

        # Calculate LBP for each radius-neighbor point combination
        for radius in radiuses:
            # Size check by radius
            required_size_for_radius = (radius * 2)

            if min(height, width) < required_size_for_radius:
                print(
                    f"      ⚠️ Radius {radius}: Size insufficient ({min(height, width)} < {required_size_for_radius}) - skipping")
                # Use default values for all neighbor point counts for this radius
                for points in points_list:
                    for feature_name in ['uniformity', 'entropy', 'mean', 'variance']:
                        column_name = f'{band_name}_lbp_{feature_name}_{radius}_{points}'
                        lbp_features[column_name] = get_default_lbp_value(feature_name)
                continue

            for points in points_list:
                try:
                    # Calculate LBP
                    lbp = local_binary_pattern(
                        normalized,
                        P=points,  # Number of neighbor points
                        R=radius,  # Radius
                        method='uniform'  # Use only uniform patterns
                    )

                    # Calculate LBP features
                    lbp_properties = calculate_lbp_properties(lbp, points)

                    # Generate column names: lbp_[feature_name]_[radius]_[neighbor_points]
                    for prop_name, prop_value in lbp_properties.items():
                        column_name = f'{band_name}_lbp_{prop_name}_{radius}_{points}'
                        lbp_features[column_name] = prop_value

                    # print(f"      ✅ R={radius}, P={points} completed")

                except Exception as e:
                    print(f"      ❌ R={radius}, P={points} failed: {str(e)}")
                    # Use default values on failure
                    for feature_name in ['uniformity', 'entropy', 'mean', 'variance']:
                        column_name = f'{band_name}_lbp_{feature_name}_{radius}_{points}'
                        lbp_features[column_name] = get_default_lbp_value(feature_name)

        successful_features = len([k for k in lbp_features.keys() if lbp_features[k] != 0])
        # print(f"   ✅ {band_name} band LBP completed: {successful_features}/{len(lbp_features)} features successful")

    except Exception as e:
        print(f"   ❌ {band_name} band LBP total failure: {str(e)}")
        lbp_features = create_default_lbp_features(band_name)

    return lbp_features


def calculate_lbp_properties(lbp_image, points):
    """
    🔢 Calculate various texture features from LBP image

    Args:
        lbp_image: LBP calculation result image
        points: Number of neighbor points (determines histogram bin count)

    Returns:
        dict: LBP features
    """

    try:
        # Maximum bin count for LBP uniform patterns is points + 2
        # (uniform patterns + non-uniform patterns)
        n_bins = points + 2

        # 1. Calculate LBP histogram
        lbp_hist, _ = np.histogram(
            lbp_image.ravel(),
            bins=n_bins,
            range=(0, n_bins)
        )

        # Normalize (convert to probabilities)
        lbp_hist = lbp_hist.astype(float)
        total_pixels = lbp_hist.sum()

        if total_pixels > 0:
            lbp_hist = lbp_hist / total_pixels
        else:
            lbp_hist = np.ones(n_bins) / n_bins  # Initialize with uniform distribution

        # 2. Calculate various LBP features
        properties = {}

        # Uniformity - Concentration of histogram
        properties['uniformity'] = float(np.sum(lbp_hist ** 2))

        # Entropy - Disorder of histogram
        # Prevent division by zero
        lbp_hist_safe = lbp_hist + 1e-8
        properties['entropy'] = float(-np.sum(lbp_hist_safe * np.log2(lbp_hist_safe)))

        # Mean - Average of LBP values
        properties['mean'] = float(np.mean(lbp_image))

        # Variance - Variance of LBP values
        properties['variance'] = float(np.var(lbp_image))

        return properties

    except Exception as e:
        print(f"      ⚠️ LBP feature calculation failed: {str(e)}")
        return {
            'uniformity': 0.0,
            'entropy': 1.0,
            'mean': 0.0,
            'variance': 0.0
        }


def create_default_lbp_features(band_name):
    """
    🔧 Generate default values when LBP calculation fails
    """
    radiuses = [1, 2, 5, 10]
    points_list = [5, 8, 10]
    feature_names = ['uniformity', 'entropy', 'mean', 'variance']

    default_features = {}

    for radius in radiuses:
        for points in points_list:
            for feature_name in feature_names:
                column_name = f'{band_name}_lbp_{feature_name}_{radius}_{points}'
                default_features[column_name] = get_default_lbp_value(feature_name)

    return default_features


def get_default_lbp_value(feature_name):
    """
    🔧 Return appropriate default value for each LBP feature
    """
    defaults = {
        'uniformity': 0.1,  # Low uniformity
        'entropy': 2.0,  # Medium entropy
        'mean': 128.0,  # Middle value
        'variance': 100.0  # Medium variance
    }
    return defaults.get(feature_name, 0.0)


def analyze_lbp_features(features_dict, band_name):
    """
    🔍 Analyze and display generated LBP features
    """
    print(f"\n📊 {band_name.upper()} band LBP feature analysis:")

    # Number of features by radius
    radiuses = [1, 2, 5, 10]
    points_list = [5, 8, 10]
    feature_names = ['uniformity', 'entropy', 'mean', 'variance']

    total_expected = len(radiuses) * len(points_list) * len(feature_names)
    print(
        f"   🎯 Expected feature count: {len(radiuses)} × {len(points_list)} × {len(feature_names)} = {total_expected}")

    # Actually generated features
    lbp_features = [key for key in features_dict.keys() if 'lbp' in key and band_name in key]
    print(f"   ✅ Actually generated feature count: {len(lbp_features)}")

    # Analysis by radius
    for radius in radiuses:
        radius_features = [f for f in lbp_features if f'_{radius}_' in f]
        print(f"   🔵 Radius {radius}: {len(radius_features)} features")

    # Analysis by neighbor points
    for points in points_list:
        points_features = [f for f in lbp_features if f'_{points}' in f]
        print(f"   🔘 Neighbors {points}: {len(points_features)} features")

    # Display some example feature values
    print(f"\n   📋 Some example feature values:")
    example_features = lbp_features[:6]  # First 6 only
    for feature_name in example_features:
        value = features_dict[feature_name]
        print(f"      {feature_name}: {value:.4f}")


def find_step3_output_file():
    """
    Automatically find output file generated from Step 3 (supports timestamp)

    Returns:
        str: Found file path or None
    """
    # Search by pattern in output folder
    patterns = [
        {
            "pattern": os.path.join("output", "step3_define_neighborhood_streaming_*.csv"),
            "description": "Research - Streaming mode (200M+ pixels, complete data)",
            "priority": 1
        },
        {
            "pattern": os.path.join("output", "step3_define_neighborhood_research_*.csv"),
            "description": "Research mode (limited pixels)",
            "priority": 2
        },
        {
            "pattern": os.path.join("output", "step3_define_neighborhood_dev_*.csv"),
            "description": "Developer mode (5 AOIs)",
            "priority": 3
        }
    ]

    # Search files by pattern
    found_files = []

    for pattern_info in patterns:
        matching_files = glob.glob(pattern_info["pattern"])

        if matching_files:
            # Select most recent if multiple files exist (based on timestamp in filename)
            latest_file = max(matching_files)

            file_size_mb = os.path.getsize(latest_file) / (1024 * 1024)

            found_files.append({
                "file": latest_file,
                "description": pattern_info["description"],
                "priority": pattern_info["priority"],
                "size_mb": file_size_mb
            })

    if not found_files:
        print("❌ Cannot find Step 3 output file!")
        print("💡 Please run step3_define_neighborhood.py first!")
        return None

    # Sort by priority
    found_files.sort(key=lambda x: x["priority"])

    # User selection if multiple files exist
    if len(found_files) > 1:
        print(f"\n🔍 Multiple Step 3 files found:")
        print(f"   Which file would you like to use?")
        print()

        for i, file_info in enumerate(found_files):
            filename = os.path.basename(file_info["file"])
            print(f"   {i + 1}. {filename}")
            print(f"      Description: {file_info['description']}")
            print(f"      Size: {file_info['size_mb']:.1f} MB")

            if "streaming" in filename:
                print(f"      ⭐ Recommended: Most complete data!")
            print()

        # Get user selection
        while True:
            try:
                choice = input(f"Select file (1-{len(found_files)}): ").strip()
                choice_idx = int(choice) - 1

                if 0 <= choice_idx < len(found_files):
                    selected_file = found_files[choice_idx]["file"]
                    print(f"   ✅ Selected file: {os.path.basename(selected_file)}")
                    return selected_file
                else:
                    print(f"❌ Please enter a number between 1 and {len(found_files)}.")
            except ValueError:
                print("❌ Please enter a number.")
    else:
        # Auto-select if only one file exists
        selected_file = found_files[0]["file"]
        filename = os.path.basename(selected_file)
        print(f"   ✅ Step 3 output file found: {filename}")
        print(f"   📊 Description: {found_files[0]['description']}")
        print(f"   💾 Size: {found_files[0]['size_mb']:.1f} MB")
        return selected_file


def analyze_neighborhoods_structure(neighborhoods_df):
    """
    Analyze neighborhoods data structure (support for multiple AOIs)

    Args:
        neighborhoods_df: DataFrame generated from Step 3
    """
    print(f"\n📊 Step 3 data structure analysis:")
    print(f"   Total pixels: {len(neighborhoods_df):,}")
    print(f"   Number of columns: {len(neighborhoods_df.columns)}")

    # Column analysis
    required_cols = ['center_x', 'center_y', 'center_class', 'neighbor_min_x', 'neighbor_max_x',
                     'neighbor_min_y', 'neighbor_max_y']
    optional_cols = ['aoi_id', 'aoi_center_x', 'aoi_center_y']

    print(f"\n   📋 Required column check:")
    for col in required_cols:
        status = "✅" if col in neighborhoods_df.columns else "❌"
        print(f"      {status} {col}")

    print(f"\n   📋 AOI-related column check:")
    aoi_mode = False
    for col in optional_cols:
        status = "✅" if col in neighborhoods_df.columns else "❌"
        print(f"      {status} {col}")
        if col == 'aoi_id' and neighborhoods_df[col].iloc[0] != 0:
            aoi_mode = True

    # AOI analysis (if available)
    if aoi_mode and 'aoi_id' in neighborhoods_df.columns:
        print(f"\n   🎯 AOI mode detected! AOI-wise analysis:")
        aoi_stats = neighborhoods_df.groupby('aoi_id').agg({
            'pixel_id': 'count',
            'center_class': lambda x: len(x.unique()),
        }).rename(columns={'pixel_id': 'pixel_count', 'center_class': 'class_count'})

        for aoi_id, stats in aoi_stats.iterrows():
            print(f"      AOI {aoi_id}: {stats['pixel_count']:,} pixels, {stats['class_count']} classes")

    # Class distribution
    if 'center_class' in neighborhoods_df.columns:
        class_counts = neighborhoods_df['center_class'].value_counts().sort_index()
        print(f"\n   🌿 Overall class distribution:")
        for class_id, count in class_counts.items():
            percentage = (count / len(neighborhoods_df)) * 100
            print(f"      Class {int(class_id)}: {count:,} ({percentage:.1f}%)")

    return aoi_mode


def extract_features_from_defined_neighborhoods(neighborhoods_csv_path,
                                                clipped_image_path):
    """
    Step 4 core: Extract all features from neighborhoods defined in Step 3

    🎯 What this function does:
    1. Load neighborhood information saved from Step 3
    2. Calculate all features from each neighborhood:
       - RGB-based vegetation indices
       - Basic statistical texture
       - Advanced texture (GLCM + LBP)
       - Band ratios
       - Comparison features

    Args:
        neighborhoods_csv_path: Neighborhood information CSV generated from Step 3
        clipped_image_path: Clipped image file

    Returns:
        DataFrame: Complete dataset with all features
    """

    print(f"\n🚀 Step 4 feature extraction start! (updated version)")
    print(f"   📦 Chunk size: Process 50,000 at a time")
    print(f"   💾 Max memory usage: 3-4GB (safe!)")
    print(f"   Neighborhood info: {neighborhoods_csv_path}")
    print(f"   Image file: {os.path.basename(clipped_image_path)}")

    # 2. Load image data
    print(f"\n📷 Loading image data...")
    with rasterio.open(clipped_image_path) as img_src:
        image_data = img_src.read()
        img_height, img_width = image_data.shape[1], image_data.shape[2]
        print(f"   Image size: {img_width} × {img_height}")
        print(f"   Number of bands: {image_data.shape[0]}")

    # Step 2: Set output file
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join("output", f"step4_tmp_to_append_chunk_{timestamp}.csv")

    # Step 3: Check total pixel count (for progress calculation)
    try:
        total_pixels = sum(1 for _ in open(neighborhoods_csv_path)) - 1  # Exclude header
        print(f"   📊 Total pixels: {total_pixels:,}")
    except:
        total_pixels = None
        print(f"   📊 Total pixels: Checking...")

    # Step 4: Initialize streaming processing variables
    processed_count = 0
    header_written = False
    chunk_size = 50000  # Process 50K pixels at a time
    start_time = time.time()
    band_names = ['red', 'green', 'blue']

    print(f"\n📊 Starting chunk-wise complete feature extraction...")

    # Step 5: 🚀 Core! Read CSV file in chunks
    for chunk_idx, neighborhoods_chunk in enumerate(pd.read_csv(neighborhoods_csv_path, chunksize=chunk_size)):

        # Show progress
        if chunk_idx % 10 == 0:
            elapsed = time.time() - start_time
            print(f"\n🔄 Processing chunk {chunk_idx + 1}... (Elapsed: {elapsed / 60:.1f}min)")
            print(f"   Current chunk size: {len(neighborhoods_chunk):,} pixels")

        # Check AOI mode
        aoi_mode = 'aoi_id' in neighborhoods_chunk.columns and neighborhoods_chunk['aoi_id'].iloc[0] != 0

        # Step 6: Extract all features from current chunk
        chunk_features = []

        for idx, row in neighborhoods_chunk.iterrows():
            # Extract basic pixel information
            center_x = int(row['center_x'])
            center_y = int(row['center_y'])
            center_class = int(row['center_class'])

            min_x = int(row['neighbor_min_x'])
            max_x = int(row['neighbor_max_x'])
            min_y = int(row['neighbor_min_y'])
            max_y = int(row['neighbor_max_y'])

            # Basic pixel information (including info from Step 3)
            pixel_features = {
                'pixel_id': int(row['pixel_id']),
                'center_x': center_x,
                'center_y': center_y,
                'center_class': center_class,
                'neighborhood_radius': int(row['neighborhood_radius']),
                'actual_width': int(row['actual_width']),
                'actual_height': int(row['actual_height']),
                'is_edge_pixel': bool(row['is_edge_pixel']),
                'center_band_1': int(row['center_band_1']),
                'center_band_2': int(row['center_band_2']),
                'center_band_3': int(row['center_band_3'])
            }

            # Add AOI information (if available)
            if aoi_mode:
                pixel_features['aoi_id'] = int(row.get('aoi_id', -1))
                pixel_features['aoi_center_x'] = int(row.get('aoi_center_x', -1))
                pixel_features['aoi_center_y'] = int(row.get('aoi_center_y', -1))

            # Step 7: Extract basic statistics + advanced texture from neighborhood
            for band_idx in range(min(3, image_data.shape[0])):  # RGB only
                neighborhood = image_data[band_idx, min_y:max_y + 1, min_x:max_x + 1]
                band_name = band_names[band_idx]

                # Basic statistics
                pixel_features[f'neighbor_band_{band_idx + 1}_mean'] = float(np.mean(neighborhood))
                pixel_features[f'neighbor_band_{band_idx + 1}_std'] = float(np.std(neighborhood))
                pixel_features[f'neighbor_band_{band_idx + 1}_min'] = int(np.min(neighborhood))
                pixel_features[f'neighbor_band_{band_idx + 1}_max'] = int(np.max(neighborhood))

                # 🚀 Advanced texture features (GLCM + LBP) - All features included!
                advanced_features = extract_advanced_texture_features(neighborhood, band_name)
                pixel_features.update(advanced_features)

            chunk_features.append(pixel_features)

        # Step 8: Convert current chunk to DataFrame
        if chunk_features:
            chunk_df = pd.DataFrame(chunk_features)

            # Step 9: 🎨 Calculate all additional features (same as existing code!)

            # Safe division function
            def safe_divide(a, b, default=1.0):
                return np.where(b != 0, a / b, default)

            # 9.1 RGB-based vegetation indices (center pixel) - All 4!
            red = chunk_df['center_band_1'].astype(float)
            green = chunk_df['center_band_2'].astype(float)
            blue = chunk_df['center_band_3'].astype(float)

            vegetation_indices = calculate_rgb_vegetation_indices(red, green, blue)
            for key, value in vegetation_indices.items():
                chunk_df[f'center_{key}'] = value

            # 9.2 Neighbor average-based vegetation indices - All 4!
            neighbor_red = chunk_df['neighbor_band_1_mean']
            neighbor_green = chunk_df['neighbor_band_2_mean']
            neighbor_blue = chunk_df['neighbor_band_3_mean']
            neighbor_indices = calculate_rgb_vegetation_indices(neighbor_red, neighbor_green, neighbor_blue)
            for key, value in neighbor_indices.items():
                chunk_df[f'neighbor_{key}'] = value

            # 9.3 Band ratios - All 6!
            chunk_df['center_red_to_green'] = safe_divide(chunk_df['center_band_1'], chunk_df['center_band_2'])
            chunk_df['center_red_to_blue'] = safe_divide(chunk_df['center_band_1'], chunk_df['center_band_3'])
            chunk_df['center_green_to_blue'] = safe_divide(chunk_df['center_band_2'], chunk_df['center_band_3'])
            chunk_df['center_green_to_red'] = safe_divide(chunk_df['center_band_2'], chunk_df['center_band_1'])
            chunk_df['center_blue_to_red'] = safe_divide(chunk_df['center_band_3'], chunk_df['center_band_1'])
            chunk_df['center_blue_to_green'] = safe_divide(chunk_df['center_band_3'], chunk_df['center_band_2'])

            # 9.4 Basic texture features - All 8!
            chunk_df['red_contrast'] = chunk_df['neighbor_band_1_max'] - chunk_df['neighbor_band_1_min']
            chunk_df['green_contrast'] = chunk_df['neighbor_band_2_max'] - chunk_df['neighbor_band_2_min']
            chunk_df['blue_contrast'] = chunk_df['neighbor_band_3_max'] - chunk_df['neighbor_band_3_min']
            chunk_df['overall_contrast'] = (chunk_df['red_contrast'] + chunk_df['green_contrast'] + chunk_df[
                'blue_contrast']) / 3

            # Coefficient of variation - All 4!
            chunk_df['red_cv'] = safe_divide(chunk_df['neighbor_band_1_std'], chunk_df['neighbor_band_1_mean'])
            chunk_df['green_cv'] = safe_divide(chunk_df['neighbor_band_2_std'], chunk_df['neighbor_band_2_mean'])
            chunk_df['blue_cv'] = safe_divide(chunk_df['neighbor_band_3_std'], chunk_df['neighbor_band_3_mean'])
            chunk_df['overall_cv'] = (chunk_df['red_cv'] + chunk_df['green_cv'] + chunk_df['blue_cv']) / 3

            # 9.5 Center vs neighbor comparison - All 3!
            chunk_df['red_center_vs_neighbor'] = chunk_df['center_band_1'] - chunk_df['neighbor_band_1_mean']
            chunk_df['green_center_vs_neighbor'] = chunk_df['center_band_2'] - chunk_df['neighbor_band_2_mean']
            chunk_df['blue_center_vs_neighbor'] = chunk_df['center_band_3'] - chunk_df['neighbor_band_3_mean']

            # 9.6 Center pixel position (within neighbor range) - All 3!
            chunk_df['red_center_position'] = safe_divide(
                chunk_df['center_band_1'] - chunk_df['neighbor_band_1_min'],
                chunk_df['neighbor_band_1_max'] - chunk_df['neighbor_band_1_min']
            )
            chunk_df['green_center_position'] = safe_divide(
                chunk_df['center_band_2'] - chunk_df['neighbor_band_2_min'],
                chunk_df['neighbor_band_2_max'] - chunk_df['neighbor_band_2_min']
            )
            chunk_df['blue_center_position'] = safe_divide(
                chunk_df['center_band_3'] - chunk_df['neighbor_band_3_min'],
                chunk_df['neighbor_band_3_max'] - chunk_df['neighbor_band_3_min']
            )

            # 9.7 Vegetation index differences - All 2!
            chunk_df['rgbvi_difference'] = chunk_df['center_rgbvi'] - chunk_df['neighbor_rgbvi']
            chunk_df['gli_difference'] = chunk_df['center_gli'] - chunk_df['neighbor_gli']

            # Step 10: 🚀 Save immediately to file and remove from memory!
            if not header_written:
                chunk_df.to_csv(output_file, index=False, mode='w')
                header_written = True
                print(f"   ✅ First chunk saved (with header)")
                print(f"   📊 Number of features: {len(chunk_df.columns)}")
            else:
                chunk_df.to_csv(output_file, index=False, mode='a', header=False)

            processed_count += len(chunk_df)

            # Step 11: Immediate memory cleanup!
            del chunk_features, chunk_df

        # Chunk-wise memory cleanup
        del neighborhoods_chunk
        gc.collect()

        # Show progress (every 100K pixels)
        if processed_count % 100000 == 0:
            elapsed_time = time.time() - start_time

            if total_pixels and processed_count > 0:
                progress_percent = (processed_count / total_pixels) * 100
                estimated_total_time = elapsed_time * (total_pixels / processed_count)
                remaining_time = estimated_total_time - elapsed_time

                print(f"      📈 Progress: {processed_count:,}/{total_pixels:,} ({progress_percent:.2f}%)")
                print(f"      ⏱️ Elapsed: {elapsed_time / 3600:.1f}hrs, Remaining: {remaining_time / 3600:.1f}hrs")
            else:
                print(f"      📈 Progress: {processed_count:,} processed")
                print(f"      ⏱️ Elapsed: {elapsed_time / 60:.1f}min")

    # Step 12: Complete!
    total_time = time.time() - start_time
    print(f"\n🎉 Complete streaming feature extraction finished!")
    print(f"   📄 Final file: {output_file}")
    print(f"   📊 Processed pixels: {processed_count:,}")
    print(f"   ⏱️ Total processing time: {total_time / 3600:.1f}hrs")

    # Check file size
    if os.path.exists(output_file):
        file_size_gb = os.path.getsize(output_file) / (1024 ** 3)
        print(f"   💾 File size: {file_size_gb:.2f} GB")

        # Check number of features
        sample_df = pd.read_csv(output_file, nrows=1)
        print(f"   🎨 Total features: {len(sample_df.columns)}")
        print(f"   🚀 This file can be used in Step 5!")

    # Completion summary
    print(f"\n✅ All preserved features:")
    print(f"   🌿 RGB vegetation indices: 8 (4 center + 4 neighbor)")
    print(f"   🎨 Band ratios: 6")
    print(f"   📐 Basic texture: 8")
    print(f"   🔍 GLCM texture: 144 (3 Distances x 4 Angles x 4 properties × 3 bands)")
    print(f"   🔍 LBP texture: 144 (4 Rad x 3 Points x 4 properties × 3 bands)")
    print(f"   ⚖️ Center vs neighbor: 3")
    print(f"   📍 Center position: 3")
    print(f"   📊 Vegetation index differences: 2")
    print(f"   📋 Basic information: 11 (including AOI)")

    return output_file


def analyze_extracted_features_with_aoi(features_df):
    """
    Analyze and visualize extracted features (AOI support added)

    🎨 Step 4 result analysis:
    1. Feature count by category
    2. Feature distribution by class
    3. Feature distribution by AOI (if available)
    4. Texture feature correlations
    5. GLCM/LBP feature importance
    """

    print(f"\n📊 Step 4 result analysis (AOI support)")
    if features_df['aoi_id'].iloc[0] == 0:
        aoi_mode = False
    else:
        aoi_mode = True
        print(f"   🎯 AOI mode detected: {len(features_df['aoi_id'].unique())} AOIs")

    # 1. Classify feature categories
    all_columns = features_df.columns.tolist()

    categories = {
        'Basic Information': [col for col in all_columns if
                  col in ['pixel_id', 'center_x', 'center_y', 'center_class', 'neighborhood_radius', 'actual_width',
                          'actual_height', 'is_edge_pixel', 'aoi_id', 'aoi_center_x', 'aoi_center_y']],
        'Center Pixel Bands': [col for col in all_columns if col.startswith('center_band_')],
        'Neighbor Basic Statistics': [col for col in all_columns if
                     any(x in col for x in ['neighbor_band_']) and 'glcm' not in col and 'lbp' not in col],
        'Vegetation Indices': [col for col in all_columns if any(x in col for x in ['rgbvi', 'gli', 'vari', 'ngrdi'])],
        'Band Ratios': [col for col in all_columns if 'to_' in col],
        'Basic Texture': [col for col in all_columns if
                   any(x in col for x in ['contrast', '_cv', 'center_vs_neighbor', 'center_position', '_difference'])],
        'GLCM Texture': [col for col in all_columns if 'glcm' in col],
        'LBP Texture': [col for col in all_columns if 'lbp' in col]
    }

    print(f"\n   📋 Feature count by category:")
    total_features = 0
    for category, features in categories.items():
        if features:
            print(f"      {category}: {len(features)}")
            total_features += len(features)

    print(f"   📊 Total features: {total_features}")

    # 2. Key feature statistics by class
    if 'center_class' in features_df.columns:
        print(f"\n📈 Key feature statistics by class:")
        key_features = ['center_rgbvi', 'center_gli', 'overall_contrast', 'overall_cv']
        available_key_features = [f for f in key_features if f in features_df.columns]

        if available_key_features:
            class_stats = features_df.groupby('center_class')[available_key_features].agg(['mean', 'std']).round(3)
            print(class_stats)

    # 3. Feature statistics by AOI (in AOI mode)
    if aoi_mode and 'center_class' in features_df.columns:
        print(f"\n🎯 Key feature statistics by AOI:")
        aoi_stats = features_df.groupby('aoi_id')[available_key_features].agg(['mean', 'std']).round(3)
        print(aoi_stats)

    # 4. Visualization
    print(f"\n🎨 Feature distribution visualization...")

    # 4.1 Vegetation index distribution (by class)
    vegetation_cols = [col for col in features_df.columns if
                       col in ['center_rgbvi', 'center_gli', 'center_vari', 'center_ngrdi']]

    if len(vegetation_cols) >= 2 and 'center_class' in features_df.columns:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()

        for i, col in enumerate(vegetation_cols[:4]):
            if i < len(axes):
                for class_id in sorted(features_df['center_class'].unique()):
                    class_data = features_df[features_df['center_class'] == class_id][col]
                    axes[i].hist(class_data, alpha=0.6, label=f'Class {class_id}', bins=20)

                axes[i].set_title(f'{col.replace("center_", "").upper()} Distribution by Class')
                axes[i].set_xlabel('Value')
                axes[i].set_ylabel('Frequency')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)

        plt.suptitle('🌿 RGB Vegetation Indices by Class', fontsize=16)
        plt.tight_layout()
        plt.show()

    # 4.2 Vegetation index distribution by AOI (in AOI mode)
    if aoi_mode and len(vegetation_cols) >= 2:
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()

        for i, col in enumerate(vegetation_cols[:4]):
            if i < len(axes):
                for aoi_id in sorted(features_df['aoi_id'].unique()):
                    aoi_data = features_df[features_df['aoi_id'] == aoi_id][col]
                    axes[i].hist(aoi_data, alpha=0.6, label=f'AOI {aoi_id}', bins=20)

                axes[i].set_title(f'{col.replace("center_", "").upper()} Distribution by AOI')
                axes[i].set_xlabel('Value')
                axes[i].set_ylabel('Frequency')
                axes[i].legend()
                axes[i].grid(True, alpha=0.3)

        plt.suptitle('🎯 RGB Vegetation Indices by AOI', fontsize=16)
        plt.tight_layout()
        plt.show()

    # 4.3 GLCM feature correlations
    glcm_cols = [col for col in features_df.columns if 'glcm' in col][:8]  # First 8

    if len(glcm_cols) > 1:
        plt.figure(figsize=(10, 8))
        correlation_matrix = features_df[glcm_cols].corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                    fmt='.2f', square=True)
        plt.title('🔍 GLCM Texture Features Correlation Matrix')
        plt.tight_layout()
        plt.show()

    print(f"   ✅ Visualization complete!")

    return categories


# =============================================================================
# Step 4 Main Execution Function (Updated Version)
# =============================================================================

def step4_complete_pipeline_updated(neighborhoods_csv_path=None, clipped_image_path=None):
    """
    Execute complete Step 4 pipeline (updated version)
    ✨ Automatic file detection, AOI support added

    🎯 What this function does:
    1. Auto-detect and load neighborhood information defined in Step 3
    2. Extract all features (basic + advanced texture)
    3. Analyze and visualize features by AOI
    4. Prepare data for Step 5

    Args:
        neighborhoods_csv_path: Step 3 result file (auto-detect if None)
        clipped_image_path: Clipped image file

    Returns:
        DataFrame: Complete feature data for Step 5
    """

    print("🚀 Execute complete Step 4 pipeline (updated version)")
    print("=" * 70)
    print("✨ New features: Automatic file detection, multiple AOI support")
    print("=" * 70)

    # 1. File path setup and auto-detection
    if neighborhoods_csv_path is None:
        print(f"\n🔍 Auto-detecting Step 3 output file...")
        neighborhoods_csv_path = find_step3_output_file()

        if neighborhoods_csv_path is None:
            print(f"❌ Cannot find Step 3 output file!")
            print(f"💡 One of the following files must exist:")
            print(f"   - step3_complete_safe_dev_neighborhoods.csv")
            print(f"   - step3_streaming_all_pixels.csv")
            print(f"💡 Please run step3_define_neighborhood.py first!")
            return None, None

    if clipped_image_path is None:
        clipped_image_path = os.path.join("output", "final_clipped.tif")

    print(f"\n⚙️ Files to use:")
    print(f"   📊 Neighborhood information: {neighborhoods_csv_path}")
    print(f"   🖼️ Image file: {os.path.basename(clipped_image_path)}")

    try:
        # 2. Extract features from neighborhoods defined in Step 3
        complete_features = extract_features_from_defined_neighborhoods(
            neighborhoods_csv_path=neighborhoods_csv_path,
            clipped_image_path=clipped_image_path
        )

        if complete_features is None:
            return None, None

        # 3. Feature analysis (AOI support)
        # Check AOI mode
        mode_type = "dev" if "dev" in neighborhoods_csv_path else "research" if "research" in neighborhoods_csv_path else "streaming"
        if mode_type == "dev":
            print(f"   🎯 AOI mode detected")
        elif mode_type == "research":
            print(f"   🔬 Research mode detected")
        else:
            print(f"   🔬 Streaming mode detected")
        complete_features_df = pd.read_csv(complete_features)
        feature_categories = analyze_extracted_features_with_aoi(complete_features_df)

        # 4. Save results (include mode information in filename)
        output_path = os.path.join("output", f"step4_complete_features_{mode_type}_with_glcm_lbp.csv")

        complete_features_df.to_csv(output_path, index=False)

        print(f"\n💾 Step 4 results saved:")
        print(f"   File: {output_path}")
        print(f"   Pixel count: {len(complete_features_df):,}")
        print(f"   Feature count: {len(complete_features_df.columns)}")

        file_size = complete_features_df.memory_usage(deep=True).sum() / 1024 / 1024
        print(f"   Memory size: {file_size:.1f} MB")

        # AOI information display
        if 'aoi_id' in complete_features_df.columns:
            aoi_count = len(complete_features_df['aoi_id'].unique())
            print(f"   AOI count: {aoi_count}")

        # 5. Step 4 completion declaration
        print(f"\n🎉 Step 4 complete! (updated version)")
        print(f"✅ Accomplished tasks:")
        print(f"   1. ✅ Auto-detect and utilize Step 3 neighborhood information")
        print(f"   2. ✅ Support multiple AOIs (automatic mode-specific processing)")
        print(f"   3. ✅ Calculate RGB-based vegetation indices (8)")
        print(f"   4. ✅ Calculate band ratios (6)")
        print(f"   5. ✅ Basic texture features (8)")
        print(f"   6. ✅ GLCM advanced texture (12)")
        print(f"   7. ✅ LBP advanced texture (6)")
        print(f"   8. ✅ Comparison features (9)")
        print(f"   9. ✅ AOI-wise feature analysis and visualization")

        # 6. Feature summary
        print(f"\n📊 Feature summary for biomass estimation:")
        for category, features in feature_categories.items():
            if features:
                print(f"   🔸 {category}: {len(features)}")

        print(f"\n🚀 Next step (Step 5):")
        print(f"   - Input file: {output_path}")
        print(f"   - Task: Generate final dataset for machine learning")
        print(f"   - Execute: python step5.py")

        print(f"\n💡 Features specialized for Sumatra biomass estimation:")
        print(f"   🌿 GLCM contrast → Detect rainforest vs plantation boundaries")
        print(f"   🌿 GLCM homogeneity → Measure palm oil plantation uniformity")
        print(f"   🌿 LBP entropy → Multi-layer tropical forest structure complexity")
        print(f"   🌿 RGB vegetation indices → Photosynthesis estimation without NIR")
        print(f"   🎯 AOI-wise analysis → Regional biomass change pattern identification")

        return complete_features_df, output_path

    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        print(f"\n💡 Solutions:")
        print(f"   1. Check if step3.py completed normally")
        print(f"   2. Check input file path: {neighborhoods_csv_path}")
        print(f"   3. Check image file path: {clipped_image_path}")
        return None, None


# =============================================================================
# Execution Section
# =============================================================================

if __name__ == "__main__":
    print("🎯 Step 4: Extract features from neighborhoods execution (updated version)")
    print("✨ Sumatra biomass estimation project")

    # Set image file path
    image_file = os.path.join("output", "final_clipped.tif")

    # Check image file existence
    if not os.path.exists(image_file):
        print(f"❌ Cannot find image file: {image_file}")
        print(f"💡 Check path or run previous steps!")
        exit(1)

    try:
        # Execute Step 4 (auto file detection)
        result_df, output_file = step4_complete_pipeline_updated(
            neighborhoods_csv_path=None,  # Auto-detect
            clipped_image_path=image_file
        )

        if result_df is not None:
            print(f"\n🎊 Step 4 successfully completed!")
            print(f"   🌿 Feature extraction for Sumatra biomass estimation complete!")
            print(f"   Next, run step5.py!")
            print(f"   Input file: {output_file}")

    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        print(f"\n💡 Solutions:")
        print(f"   1. Check if step3.py completed normally")
        print(f"   2. Check if file paths are correct")
        print(f"   3. Check if sufficient memory is available")
        print(f"   4. Generate small sample with developer mode in step3.py")