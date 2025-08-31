# step 3, 4

import rasterio
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from rasterio.plot import show
import os

# =============================================================================
# Step 3: Load the Files in Python
# =============================================================================

# Set file paths
clipped_image_path = os.path.join("output", "final_clipped.tif")
clipped_label_path = os.path.join("data", "reprojected_aoi_mask.tif")

print("🔍 Step 3: Loading files...")

# 3.1 Load image file (R, G, B, NIR bands)
with rasterio.open(clipped_image_path) as img_src:
    # Read image data (all bands)
    image_data = img_src.read()  # Shape: (bands, height, width)
    image_transform = img_src.transform  # Geographic coordinate transformation info
    image_crs = img_src.crs  # Coordinate system info
    image_shape = image_data.shape

    print(f"📸 Image file information:")
    print(f"   - Number of bands: {image_shape[0]}")
    print(f"   - Height: {image_shape[1]} pixels")
    print(f"   - Width: {image_shape[2]} pixels")
    print(f"   - Total pixels: {image_shape[1] * image_shape[2]:,}")
    print(f"   - Coordinate system: {image_crs}")

# 3.2 Load label file (vegetation classes)
with rasterio.open(clipped_label_path) as label_src:
    # Read label data
    label_data = label_src.read(1)  # Read only the first (and only) band
    label_transform = label_src.transform
    label_crs = label_src.crs
    label_shape = label_data.shape

    print(f"\n🏷️  Label file information:")
    print(f"   - Height: {label_shape[0]} pixels")
    print(f"   - Width: {label_shape[1]} pixels")
    print(f"   - Coordinate system: {label_crs}")

    # Check classes in labels
    unique_classes = np.unique(label_data)
    unique_classes = unique_classes[~np.isnan(unique_classes)]  # Remove NaN
    unique_classes = unique_classes[unique_classes != 0]  # Remove 0
    print(f"   - Found vegetation classes: {unique_classes}")
    print(f"   - Number of classes: {len(unique_classes)}")

# 3.3 Check and validate data format
print(f"\n✅ Data validation:")
if image_shape[1:] == label_shape:
    print("   - Image and label sizes match! ✅")
else:
    print("   - ⚠️ Warning: Image and label sizes differ!")
    print(f"     Image: {image_shape[1:]} vs Label: {label_shape}")

# =============================================================================
# Step 4: Build coordinate-class mapping (Memory-efficient chunk processing method)
# =============================================================================

print(f"\n🔍 Step 4: Building coordinate-class mapping...")
print(f"💡 Using memory-efficient chunk processing method!")

# 4.1 Find valid pixels (non-NaN and non-zero pixels)
valid_mask = (~np.isnan(label_data)) & (label_data != 0)
valid_rows, valid_cols = np.where(valid_mask)

print(f"   - Number of valid pixels: {len(valid_rows):,} / {label_data.size:,}")
print(f"   - Valid pixel ratio: {len(valid_rows) / label_data.size * 100:.1f}%")

# 4.2 Set chunk size (memory protection)
CHUNK_SIZE = 50000  # Process 50,000 pixels at a time (memory safe)
total_pixels = len(valid_rows)
num_chunks = (total_pixels + CHUNK_SIZE - 1) // CHUNK_SIZE  # Ceiling calculation

print(f"   - Chunk size: {CHUNK_SIZE:,} pixels/chunk")
print(f"   - Total chunks: {num_chunks:,}")
print(f"   - Expected processing time: approximately {num_chunks * 0.5:.0f} minutes")

# 4.3 Set output CSV file
output_csv_path = os.path.join("output", "step2_pixel_dataset_complete.csv")
header_written = False

print(f"\n📊 Starting chunk-by-chunk processing...")

# Variables for class-wise statistics
total_processed = 0
class_counts_total = {}

# 4.4 Process by chunks
for chunk_idx in range(num_chunks):
    start_idx = chunk_idx * CHUNK_SIZE
    end_idx = min((chunk_idx + 1) * CHUNK_SIZE, total_pixels)

    print(f"\n🔄 Processing chunk {chunk_idx + 1}/{num_chunks}...")
    print(f"   Pixel range: {start_idx:,} ~ {end_idx - 1:,}")

    # Current chunk pixels
    chunk_rows = valid_rows[start_idx:end_idx]
    chunk_cols = valid_cols[start_idx:end_idx]

    # List for storing current chunk data
    chunk_pixel_data = []

    # Process each pixel in current chunk
    for i in range(len(chunk_rows)):
        row = chunk_rows[i]
        col = chunk_cols[i]

        # Get label value
        label_value = label_data[row, col]

        # Check NaN value (additional safety measure)
        if np.isnan(label_value):
            continue

        # Collect pixel information
        pixel_info = {
            'x': col,  # Column (x coordinate)
            'y': row,  # Row (y coordinate)
            'class': int(label_value)  # Vegetation class
        }

        # Add image band values
        for band_idx in range(image_data.shape[0]):
            pixel_info[f'band_{band_idx + 1}'] = int(image_data[band_idx, row, col])

        chunk_pixel_data.append(pixel_info)

    # Convert current chunk to DataFrame
    chunk_df = pd.DataFrame(chunk_pixel_data)

    if len(chunk_df) > 0:
        # Append to CSV file (first chunk includes header, others without header)
        if not header_written:
            chunk_df.to_csv(output_csv_path, index=False, mode='w')
            header_written = True
            print(f"   ✅ First chunk saved successfully (with header)")
        else:
            chunk_df.to_csv(output_csv_path, index=False, mode='a', header=False)
            print(f"   ✅ Chunk saved successfully")

        # Update statistics
        total_processed += len(chunk_df)
        chunk_class_counts = chunk_df['class'].value_counts()
        for class_id, count in chunk_class_counts.items():
            if class_id in class_counts_total:
                class_counts_total[class_id] += count
            else:
                class_counts_total[class_id] = count

        print(f"   📈 Chunk statistics: {len(chunk_df):,} pixels processed")
        print(f"   📈 Overall progress: {total_processed:,}/{total_pixels:,} ({total_processed / total_pixels * 100:.1f}%)")
    else:
        print(f"   ⚠️ No valid pixels in this chunk.")

print(f"\n🎉 All chunks processed successfully!")

# 4.5 Output final statistics
print(f"\n📊 Final results:")
print(f"   - Total pixels processed: {total_processed:,}")
print(f"   - Saved file: {output_csv_path}")

# Check file size
if os.path.exists(output_csv_path):
    file_size = os.path.getsize(output_csv_path) / (1024 * 1024)  # MB units
    print(f"   - File size: {file_size:.1f} MB")

print(f"\n🌿 Class-wise pixel distribution:")
for class_id in sorted(class_counts_total.keys()):
    count = class_counts_total[class_id]
    percentage = count / total_processed * 100
    print(f"   - Class {class_id}: {count:,} ({percentage:.1f}%)")

# 4.6 Check sample data
print(f"\n📋 Result file preview:")
if os.path.exists(output_csv_path):
    sample_df = pd.read_csv(output_csv_path, nrows=5)
    print(sample_df)

print(f"\n🎉 Step 2 completed!")
print(f"   💾 All pixels have been saved to '{output_csv_path}' file!")
print(f"   🚀 You can now proceed to the next step, Step 3!")