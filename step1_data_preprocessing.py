import os
import glob
import rasterio
from rasterio.merge import merge
from rasterio.mask import mask
from rasterio.enums import Resampling
from rasterio.warp import calculate_default_transform, reproject
from rasterio.crs import CRS
import geopandas as gpd
from shapely.geometry import box
import numpy as np
from tqdm import tqdm
import warnings

# Filter warning messages (optional)
warnings.filterwarnings('ignore', category=rasterio.errors.NotGeoreferencedWarning)


class GeoTIFFProcessor:
    def __init__(self, input_dir, output_dir):
        """
        Initialize GeoTIFF processing class

        Args:
            input_dir (str): Directory path containing input TIF files
            output_dir (str): Directory path to save output files
        """
        self.input_dir = input_dir
        self.output_dir = output_dir

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

    def get_tif_files(self):
        """
        Get TIF file paths from input directory and all subdirectories

        Returns:
            list: List of TIF file paths
        """
        tif_files = []

        # Method 1: Recursive search using glob (Python 3.5+)
        print(f"Searching for TIF files in '{self.input_dir}' directory and all subdirectories...")

        # Search for .tif files (including subdirectories)
        pattern_tif = os.path.join(self.input_dir, "**", "*.tif")
        tif_files.extend(glob.glob(pattern_tif, recursive=True))

        # Also search for .tiff files (including subdirectories)
        pattern_tiff = os.path.join(self.input_dir, "**", "*.tiff")
        tif_files.extend(glob.glob(pattern_tiff, recursive=True))

        # Remove duplicates (in case same file is found twice)
        tif_files = list(set(tif_files))

        # Display file count by directory
        self.show_directory_structure(tif_files)

        print(f"Total TIF files found: {len(tif_files)}")
        return sorted(tif_files)

    def show_directory_structure(self, file_list):
        """
        Display directory structure of found files

        Args:
            file_list (list): List of file paths
        """
        if not file_list:
            print("No TIF files found.")
            return

        # Count files by directory
        dir_counts = {}

        for file_path in file_list:
            # Convert to relative path
            rel_path = os.path.relpath(file_path, self.input_dir)
            dir_name = os.path.dirname(rel_path)

            # If it's the top-level directory
            if dir_name == '' or dir_name == '.':
                dir_name = '(root directory)'

            if dir_name not in dir_counts:
                dir_counts[dir_name] = []
            dir_counts[dir_name].append(os.path.basename(file_path))

        # Output results
        print("\n📁 Directory structure of found files:")
        for dir_name, files in sorted(dir_counts.items()):
            print(f"  📂 {dir_name}: {len(files)} files")

            # Display file names if 5 files or fewer
            if len(files) <= 5:
                for file_name in sorted(files):
                    print(f"    └── {file_name}")
            else:
                # If many files, show only first 3
                for file_name in sorted(files)[:3]:
                    print(f"    └── {file_name}")
                print(f"    └── ... (and {len(files) - 3} more)")
        print()

    def check_and_set_crs(self, input_path, output_path, target_crs="EPSG:32748"):
        """
        Check file coordinate system and unify to target coordinate system (simple setting method)

        Args:
            input_path (str): Input file path
            output_path (str): Output file path
            target_crs (str): Coordinate system to set (default: UTM 48S WGS84)

        Returns:
            str: Path of processed file
        """
        try:
            with rasterio.open(input_path) as src:
                src_crs = src.crs
                target_crs_obj = CRS.from_string(target_crs)

                # If no coordinate system or LOCAL_CS -> set to target coordinate system
                if src_crs is None or (src_crs and "LOCAL_CS" in str(src_crs)):
                    if src_crs is None:
                        print(f"File {os.path.basename(input_path)}: No coordinate system -> Set to {target_crs}")
                    else:
                        print(f"File {os.path.basename(input_path)}: LOCAL_CS -> Set to {target_crs} (no reprojection)")

                    # Copy metadata and set coordinate system (no reprojection)
                    profile = src.profile.copy()
                    profile['crs'] = target_crs_obj

                    # Read data (as original)
                    data = src.read()

                    # Save with only coordinate system changed
                    with rasterio.open(output_path, 'w', **profile) as dst:
                        dst.write(data)

                    return output_path

                # If already target coordinate system or other valid coordinate system
                else:
                    print(f"File {os.path.basename(input_path)}: Already {src_crs} coordinate system (maintain)")
                    return input_path

        except Exception as e:
            print(f"Error occurred during coordinate system setting {input_path}: {str(e)}")
            return input_path

    def downsample_file(self, input_path, output_path, scale_factor=4):
        """
        Downsample a single GeoTIFF file

        Args:
            input_path (str): Input file path
            output_path (str): Output file path
            scale_factor (int): Downsampling ratio (5cm->20cm = 4x)
        """
        try:
            with rasterio.open(input_path) as src:
                # Calculate new resolution
                new_width = src.width // scale_factor
                new_height = src.height // scale_factor

                # Calculate new transform matrix
                transform = src.transform * src.transform.scale(
                    (src.width / new_width),
                    (src.height / new_height)
                )

                # Update metadata
                profile = src.profile.copy()
                profile.update({
                    'width': new_width,
                    'height': new_height,
                    'transform': transform
                })

                # Read downsampled data
                data = src.read(
                    out_shape=(src.count, new_height, new_width),
                    resampling=Resampling.bilinear
                )

                # Save result
                with rasterio.open(output_path, 'w', **profile) as dst:
                    dst.write(data)

        except Exception as e:
            print(f"Error occurred while processing file {input_path}: {str(e)}")
            return False

        return True

    def process_files_with_crs_check(self, scale_factor=4):
        """
        Perform coordinate system check and downsampling together

        Args:
            scale_factor (int): Downsampling ratio

        Returns:
            list: List of processed file paths
        """
        tif_files = self.get_tif_files()
        processed_files = []

        # Directory to save coordinate system checked files
        crs_checked_dir = os.path.join(self.output_dir, "crs_checked")
        os.makedirs(crs_checked_dir, exist_ok=True)

        # Directory to save downsampled files
        downsample_dir = os.path.join(self.output_dir, "downsampled")
        os.makedirs(downsample_dir, exist_ok=True)

        print(f"Starting coordinate system check and downsampling (5cm -> 20cm, ratio: 1/{scale_factor})")

        for tif_file in tqdm(tif_files, desc="File processing progress"):
            filename = os.path.basename(tif_file)

            # Step 1: Check and set coordinate system
            crs_checked_path = os.path.join(crs_checked_dir, f"crs_{filename}")
            processed_file = self.check_and_set_crs(tif_file, crs_checked_path)

            # Step 2: Downsampling
            downsample_output = os.path.join(downsample_dir, f"downsampled_{filename}")

            if self.downsample_file(processed_file, downsample_output, scale_factor):
                processed_files.append(downsample_output)

        print(f"Processing completed: {len(processed_files)} files")
        return processed_files

    def merge_files(self, file_list, output_path):
        """
        Merge multiple GeoTIFF files into one

        Args:
            file_list (list): List of file paths to merge
            output_path (str): Output path of merged file

        Returns:
            str: Path of merged file (on success) or None (on failure)
        """
        try:
            print("Starting file merge...")

            # Open files and merge
            src_files_to_mosaic = []

            for file_path in file_list:
                src = rasterio.open(file_path)
                src_files_to_mosaic.append(src)

            # Perform merge
            mosaic, out_trans = merge(src_files_to_mosaic)

            # Get metadata (based on first file)
            out_meta = src_files_to_mosaic[0].meta.copy()

            # Update metadata
            out_meta.update({
                "driver": "GTiff",
                "height": mosaic.shape[1],
                "width": mosaic.shape[2],
                "transform": out_trans,
                "compress": "lzw"  # Apply compression to reduce file size
            })

            # Save merged file
            with rasterio.open(output_path, "w", **out_meta) as dest:
                dest.write(mosaic)

            # Close files
            for src in src_files_to_mosaic:
                src.close()

            print(f"Merge completed: {output_path}")
            return output_path

        except Exception as e:
            print(f"Error occurred during merge: {str(e)}")
            return None

    def merge_files_memory_efficient(self, file_list, output_path, batch_size=10):
        """
        Memory efficient file merge (for large files)

        Args:
            file_list (list): List of file paths to merge
            output_path (str): Output path of merged file
            batch_size (int): Number of files to process at once (default: 10)

        Returns:
            str: Path of merged file (on success) or None (on failure)
        """
        try:
            print(f"Starting memory efficient file merge... (batch size: {batch_size})")

            if len(file_list) <= batch_size:
                # Use basic merge if file count is small
                return self.merge_files(file_list, output_path)

            # Process files in batches
            temp_files = []
            temp_dir = os.path.join(self.output_dir, "temp_merge")
            os.makedirs(temp_dir, exist_ok=True)

            print(f"Processing total {len(file_list)} files in batches of {batch_size}...")

            # Step 1: Merge files batch by batch
            for i in range(0, len(file_list), batch_size):
                batch_files = file_list[i:i + batch_size]
                batch_output = os.path.join(temp_dir, f"batch_{i // batch_size + 1}.tif")

                print(f"Processing batch {i // batch_size + 1}/{(len(file_list) - 1) // batch_size + 1}...")

                if self.merge_files(batch_files, batch_output):
                    temp_files.append(batch_output)
                else:
                    print(f"Batch {i // batch_size + 1} merge failed")
                    return None

            # Step 2: Final merge of batches
            print("Final merge of batches...")
            final_result = self.merge_files(temp_files, output_path)

            # Clean up temporary files
            print("Cleaning up temporary files...")
            for temp_file in temp_files:
                try:
                    os.remove(temp_file)
                except:
                    pass

            try:
                os.rmdir(temp_dir)
            except:
                pass

            return final_result

        except Exception as e:
            print(f"Error occurred during memory efficient merge: {str(e)}")
            return None


    def clip_with_raster_mask(self, input_raster_path, mask_raster_path, output_path, use_all_valid=True):
        """
        Clipping using raster mask
        (Suitable for AOI with multiple circular buffers distributed)

        Args:
            input_raster_path (str): Input raster path to clip
            mask_raster_path (str): Mask raster path (AOI TIF file)
            output_path (str): Output file path
            use_all_valid (bool): If True, use all non-nan values as AOI (default: True)

        Returns:
            str: Path of clipped file (on success) or None (on failure)
        """
        try:
            print("Starting clipping with raster mask...")

            with rasterio.open(input_raster_path) as src:
                with rasterio.open(mask_raster_path) as mask_src:

                    # Check if mask and input raster have same coordinate system
                    if src.crs != mask_src.crs:
                        print(f"Coordinate system mismatch: input({src.crs}) vs mask({mask_src.crs})")
                        print("Converting mask to input file coordinate system...")

                        # Reproject mask to same coordinate system as input file
                        transform, width, height = calculate_default_transform(
                            mask_src.crs, src.crs, mask_src.width, mask_src.height, *mask_src.bounds)

                        # Create reprojected mask
                        mask_data_reprojected = np.zeros((height, width), dtype=mask_src.dtypes[0])

                        reproject(
                            source=mask_src.read(1),
                            destination=mask_data_reprojected,
                            src_transform=mask_src.transform,
                            src_crs=mask_src.crs,
                            dst_transform=transform,
                            dst_crs=src.crs,
                            resampling=Resampling.nearest
                        )

                        mask_data = mask_data_reprojected
                        mask_transform = transform

                    else:
                        # Use mask data directly if coordinate systems are same
                        mask_data = mask_src.read(1)
                        mask_transform = mask_src.transform

                    # Align mask resolution/extent with input raster
                    print("Resampling mask to match input raster resolution...")

                    # Resample mask to same resolution as input raster
                    mask_resampled = np.zeros((src.height, src.width), dtype=mask_data.dtype)

                    reproject(
                        source=mask_data,
                        destination=mask_resampled,
                        src_transform=mask_transform,
                        src_crs=mask_src.crs if src.crs == mask_src.crs else src.crs,
                        dst_transform=src.transform,
                        dst_crs=src.crs,
                        resampling=Resampling.nearest
                    )

                    # Read input data
                    input_data = src.read()

                    # Apply mask (use all non-nan values as AOI)
                    if use_all_valid:
                        print("Applying mask... (using all valid areas that are not nan as AOI)")

                        # Find nan areas (exclude nan areas, keep all others)
                        mask_condition = np.isnan(mask_resampled)

                        # Statistics
                        valid_pixels = np.sum(~mask_condition)  # Number of non-nan pixels
                        total_pixels = mask_resampled.size

                        print(f"Valid data area: {valid_pixels:,} / {total_pixels:,} pixels")

                    else:
                        # Existing method (use only specific values)
                        print(f"Applying mask... (valid area value: {mask_value})")
                        mask_condition = mask_resampled != mask_value
                        valid_pixels = np.sum(mask_resampled == mask_value)
                        total_pixels = mask_resampled.size

                    # Apply mask to each band
                    for band_idx in range(input_data.shape[0]):
                        input_data[band_idx][mask_condition] = src.nodata if src.nodata is not None else 0

                    # Set output metadata
                    out_meta = src.meta.copy()
                    out_meta.update({
                        "compress": "lzw",
                        "nodata": src.nodata if src.nodata is not None else 0
                    })

                    # Save result
                    with rasterio.open(output_path, "w", **out_meta) as dest:
                        dest.write(input_data)

                    # Output statistics
                    coverage_percent = (valid_pixels / total_pixels) * 100

                    print(f"Clipping completed: {output_path}")
                    print(f"Valid pixels: {valid_pixels:,} / {total_pixels:,} ({coverage_percent:.1f}%)")

                    return output_path

        except Exception as e:
            print(f"Error occurred during raster mask clipping: {str(e)}")
            return None

    def analyze_mask_file(self, mask_path):
        """
        Analyze mask file (for debugging)

        Args:
            mask_path (str): Mask file path
        """
        try:
            with rasterio.open(mask_path) as mask_src:
                mask_data = mask_src.read(1)

                print(f"\n=== Mask File Analysis: {os.path.basename(mask_path)} ===")
                print(f"Size: {mask_src.width} x {mask_src.height}")
                print(f"Coordinate system: {mask_src.crs}")
                print(f"Data type: {mask_src.dtypes[0]}")
                print(f"NoData value: {mask_src.nodata}")

                # Analyze unique values
                unique_values = np.unique(mask_data)
                print(f"Unique values: {unique_values}")

                # Calculate pixel count for each value
                for value in unique_values:
                    count = np.sum(mask_data == value)
                    percent = (count / mask_data.size) * 100
                    print(f"  Value {value}: {count:,} pixels ({percent:.1f}%)")

        except Exception as e:
            print(f"Error during mask file analysis: {str(e)}")


def main():
    """
    Main processing function
    """
    # Path settings (user specified paths)
    input_directory = "data"  # Directory containing TIF files
    output_directory = "output"  # Directory to save result files
    aoi_mask_file = os.path.join("data", "Rasterized_Landuse.tif")  # AOI mask file path (TIF with circular buffers)

    # Initialize processor
    processor = GeoTIFFProcessor(input_directory, output_directory)

    try:
        # Analyze AOI mask file (optional)
        if os.path.exists(aoi_mask_file):
            processor.analyze_mask_file(aoi_mask_file)

        # Step 1: Coordinate system check and downsampling (stronger downsampling)
        print("\n" + "=" * 60)
        print("Step 1: Coordinate system check and downsampling")
        print("=" * 60)
        #processed_files = processor.process_files_with_crs_check(scale_factor=4)
        processed_files = processor.process_files_with_crs_check(scale_factor=2)
        # Original 2022 file resolution is 10cm

        if not processed_files:
            print("No files to process.")
            return

        # Step 2: Merge (try with regular method)
        print("\n" + "=" * 60)
        print("Step 2: File merge")
        print("=" * 60)
        merged_file = os.path.join(output_directory, "merged_downsampled.tif")
        #merged_result = processor.merge_files(processed_files, merged_file)
        merged_result = processor.merge_files_memory_efficient(processed_files, merged_file, batch_size=5)

        if not merged_result:
            print("File merge failed.")
            return

        # Step 3: Clip with AOI raster mask (use all non-nan values)
        print("\n" + "=" * 60)
        print("Step 3: AOI raster mask clipping (use all valid areas)")
        print("=" * 60)

        if os.path.exists(aoi_mask_file):
            # Use all valid data areas that are not nan as AOI
            clipped_file = os.path.join(output_directory, "final_clipped.tif")
            final_result = processor.clip_with_raster_mask(
                merged_result,
                aoi_mask_file,
                clipped_file,
                use_all_valid=True  # Use all non-nan values as AOI
            )
        else:
            print(f"AOI mask file not found: {aoi_mask_file}")
            print("Please check the AOI file path.")
            return

        if final_result:
            print("\n" + "=" * 60)
            print("Processing completed!")
            print("=" * 60)
            print(f"Final result file: {final_result}")

            # Output file size information
            original_size = sum(os.path.getsize(f) for f in processor.get_tif_files())
            final_size = os.path.getsize(final_result)

            print(f"Original files total size: {original_size / (1024 ** 3):.2f} GB")
            print(f"Final file size: {final_size / (1024 ** 2):.2f} MB")
            print(f"Size reduction rate: {(1 - final_size / original_size) * 100:.1f}%")
        else:
            print("Clipping failed.")

    except Exception as e:
        print(f"Error occurred during processing: {str(e)}")


if __name__ == "__main__":
    main()