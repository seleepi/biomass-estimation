import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import os
import warnings

warnings.filterwarnings('ignore')

# =============================================================================
# Step 5: Create a Dataset for Machine Learning
# 🎯 Prepare final ML-ready dataset from step4 features
# ✨ Preserve coordinates while removing them from training features
# =============================================================================

print("🎯 Step 5: Prepare Dataset for Machine Learning")
print("✨ Sumatra Biomass Estimation Project")
print("=" * 60)


def load_step4_features(input_file=None):
    """
    Load feature dataset from step4

    Args:
        input_file (str): Path to step4 output file

    Returns:
        pd.DataFrame: Loaded feature dataset
    """

    print("\n📊 Loading step4 feature dataset...")

    # Auto-detect step4 output file if not provided
    if input_file is None:
        possible_files = [
            os.path.join("output", "step4_complete_features_dev_with_glcm_lbp.csv"),
            os.path.join("output", "step4_complete_features_research_with_glcm_lbp.csv"),
            os.path.join("output", "step4_complete_features_streaming_with_glcm_lbp.csv")
        ]

        print("   🔍 Auto-detecting step4 output file...")
        for filename in possible_files:
            if os.path.exists(filename):
                input_file = filename
                print(f"   ✅ Found: {filename}")
                break

        if input_file is None:
            print("❌ ERROR: Could not find step4 output file!")
            print("💡 Please run step4.py first or specify file path manually")
            return None

    # Load the dataset
    try:
        df = pd.read_csv(input_file)
        print(f"   ✅ Successfully loaded: {len(df):,} pixels, {len(df.columns)} columns")

        # Basic data info
        print(f"\n📋 Dataset Basic Info:")
        print(f"   📏 Shape: {df.shape}")
        print(f"   💾 Memory usage: {df.memory_usage(deep=True).sum() / 1024 / 1024:.1f} MB")
        print(f"   ❓ Missing values: {df.isnull().sum().sum()}")

        return df

    except FileNotFoundError:
        print(f"❌ ERROR: File not found: {input_file}")
        return None
    except Exception as e:
        print(f"❌ ERROR loading file: {str(e)}")
        return None


def get_land_use_name(class_id):
    """
    Convert class ID to actual land use name

    Args:
        class_id (int): Numeric class identifier

    Returns:
        str: Land use name
    """
    land_use_mapping = {
        1: "Oil palm",
        2: "Agriculture",
        3: "Shrubland",
        4: "Forest",
        5: "Bare",
        6: "Rubber",
        7: "Roads",
        8: "Settlements",
        9: "Water"
    }
    return land_use_mapping.get(class_id, f"Unknown_{class_id}")


def analyze_class_distribution(df, target_column='center_class'):
    """
    Analyze and display class distribution

    Args:
        df (pd.DataFrame): Input dataset
        target_column (str): Name of target column
    """

    print(f"\n🌿 Land Use Class Distribution:")

    if target_column not in df.columns:
        print(f"❌ ERROR: Target column '{target_column}' not found!")
        return

    class_counts = df[target_column].value_counts().sort_index()
    total_samples = len(df)

    for class_id, count in class_counts.items():
        percentage = (count / total_samples) * 100
        land_use_name = get_land_use_name(int(class_id))
        print(f"   Class {int(class_id)} ({land_use_name}): {count:,} pixels ({percentage:.1f}%)")

    return class_counts


def identify_columns_by_type(df):
    """
    Identify and categorize columns for ML preparation

    Args:
        df (pd.DataFrame): Input dataset

    Returns:
        dict: Dictionary containing different column types
    """

    print(f"\n🔍 Analyzing column types for ML preparation...")

    all_columns = df.columns.tolist()

    # Coordinate columns (to preserve separately)
    coordinate_columns = [col for col in all_columns if any(keyword in col.lower() for keyword in
                                                            ['center_x', 'center_y', 'pixel_id'])]

    # Source/metadata columns (to remove from ML features)
    source_columns = []

    # AOI information columns
    aoi_columns = [col for col in all_columns if 'aoi' in col.lower()]
    source_columns.extend(aoi_columns)

    # Neighborhood boundary information (internal processing info)
    boundary_columns = [col for col in all_columns if any(keyword in col for keyword in
                                                          ['neighbor_min_x', 'neighbor_max_x', 'neighbor_min_y',
                                                           'neighbor_max_y'])]
    source_columns.extend(boundary_columns)

    # Processing metadata
    metadata_columns = [col for col in all_columns if any(keyword in col for keyword in
                                                          ['neighborhood_radius', 'actual_width', 'actual_height',
                                                           'is_edge_pixel'])]
    source_columns.extend(metadata_columns)

    # Remove duplicates
    source_columns = list(set(source_columns))

    # Target column
    target_column = 'center_class'

    # Feature columns (for ML training)
    excluded_columns = coordinate_columns + source_columns + [target_column]
    feature_columns = [col for col in all_columns if col not in excluded_columns]

    # Categorize features for better understanding
    feature_categories = categorize_ml_features(feature_columns)

    column_info = {
        'coordinate_columns': coordinate_columns,
        'source_columns': source_columns,
        'feature_columns': feature_columns,
        'target_column': target_column,
        'feature_categories': feature_categories
    }

    # Display results
    print(f"\n📋 Column Classification Results:")
    print(f"   📍 Coordinate columns ({len(coordinate_columns)}): {coordinate_columns}")
    print(f"   📤 Source columns to remove ({len(source_columns)}): {source_columns}")
    print(f"   🎯 Target column: {target_column}")
    print(f"   🔧 ML feature columns: {len(feature_columns)} total")

    print(f"\n📊 Feature Categories:")
    for category, features in feature_categories.items():
        if features:
            print(f"   🔸 {category}: {len(features)} features")

    return column_info


def categorize_ml_features(feature_columns):
    """
    Categorize ML features by type for better understanding

    Args:
        feature_columns (list): List of feature column names

    Returns:
        dict: Categorized features
    """

    categories = {
        'Center Pixel Bands': [col for col in feature_columns if col.startswith('center_band_')],
        'Neighbor Statistics': [col for col in feature_columns if
                                'neighbor_band_' in col and 'glcm' not in col and 'lbp' not in col],
        'Vegetation Indices': [col for col in feature_columns if
                               any(keyword in col for keyword in ['rgbvi', 'gli', 'vari', 'ngrdi'])],
        'Band Ratios': [col for col in feature_columns if '_to_' in col],
        'Basic Texture': [col for col in feature_columns if any(
            keyword in col for keyword in ['contrast', '_cv', 'center_vs_neighbor', 'center_position', '_difference'])],
        'GLCM Texture': [col for col in feature_columns if 'glcm' in col],
        'LBP Texture': [col for col in feature_columns if 'lbp' in col]
    }

    return categories


def prepare_coordinate_info(df, coordinate_columns, target_column):
    """
    Extract and prepare coordinate information for later matching

    Args:
        df (pd.DataFrame): Original dataset
        coordinate_columns (list): List of coordinate column names
        target_column (str): Name of target column

    Returns:
        pd.DataFrame: Coordinate information dataframe
    """

    print(f"\n📍 Preparing coordinate information for later matching...")

    # Essential coordinate info
    coord_info_columns = coordinate_columns + [target_column]

    # Add any missing essential columns
    if 'pixel_id' not in coordinate_columns and 'pixel_id' in df.columns:
        coord_info_columns.append('pixel_id')

    coordinate_info = df[coord_info_columns].copy()

    # Add index for perfect matching
    coordinate_info['original_index'] = df.index

    print(f"   ✅ Coordinate info shape: {coordinate_info.shape}")
    print(f"   📋 Columns: {list(coordinate_info.columns)}")

    return coordinate_info


def create_ml_features_and_target(df, feature_columns, target_column):
    """
    Create ML-ready feature matrix and target vector

    Args:
        df (pd.DataFrame): Original dataset
        feature_columns (list): List of feature column names
        target_column (str): Name of target column

    Returns:
        tuple: (X, y) where X is feature matrix and y is target vector
    """

    print(f"\n🏗️ Creating ML feature matrix and target vector...")

    # Create feature matrix (X)
    X = df[feature_columns].copy()

    # Create target vector (y)
    y = df[target_column].copy()

    print(f"   ✅ Feature matrix (X): {X.shape}")
    print(f"   ✅ Target vector (y): {y.shape}")

    # Optimize data types for memory efficiency
    print(f"   🔧 Optimizing data types...")

    # Convert float64 to float32 (save memory)
    float_columns = X.select_dtypes(include=['float64']).columns
    if len(float_columns) > 0:
        X[float_columns] = X[float_columns].astype('float32')
        print(f"      📉 Converted {len(float_columns)} columns to float32")

    # Convert target to int32
    y = y.astype('int32')

    # Calculate memory usage
    memory_mb = (X.memory_usage(deep=True).sum() + y.memory_usage(deep=True)) / 1024 / 1024
    print(f"   💾 Optimized memory usage: {memory_mb:.1f} MB")

    return X, y


def perform_train_validation_test_split(X, y, coordinate_info, test_size=0.2, val_size=0.2, random_state=42):
    """
    Split dataset into train/validation/test sets

    Args:
        X (pd.DataFrame): Feature matrix
        y (pd.Series): Target vector
        coordinate_info (pd.DataFrame): Coordinate information
        test_size (float): Proportion of test set
        val_size (float): Proportion of validation set (from remaining after test split)
        random_state (int): Random seed for reproducibility

    Returns:
        dict: Dictionary containing all splits with indices for matching
    """

    print(f"\n🔄 Performing train/validation/test split...")
    print(f"   📊 Test size: {test_size * 100:.0f}%")
    print(f"   📊 Validation size: {val_size * 100:.0f}% (of remaining)")
    print(f"   📊 Train size: {(1 - test_size) * (1 - val_size) * 100:.0f}%")

    # First split: separate test set
    X_temp, X_test, y_temp, y_test, idx_temp, idx_test = train_test_split(
        X, y, X.index,
        test_size=test_size,
        random_state=random_state,
        stratify=y  # Maintain class distribution
    )

    # Second split: separate train and validation from remaining data
    X_train, X_val, y_train, y_val, idx_train, idx_val = train_test_split(
        X_temp, y_temp, idx_temp,
        test_size=val_size,
        random_state=random_state,
        stratify=y_temp  # Maintain class distribution
    )

    # Extract corresponding coordinate information
    coord_train = coordinate_info.loc[idx_train].copy()
    coord_val = coordinate_info.loc[idx_val].copy()
    coord_test = coordinate_info.loc[idx_test].copy()

    # Create splits dictionary
    splits = {
        'train': {
            'X': X_train,
            'y': y_train,
            'coordinates': coord_train,
            'indices': idx_train
        },
        'validation': {
            'X': X_val,
            'y': y_val,
            'coordinates': coord_val,
            'indices': idx_val
        },
        'test': {
            'X': X_test,
            'y': y_test,
            'coordinates': coord_test,
            'indices': idx_test
        }
    }

    # Display split information
    print(f"\n📈 Split Results:")
    for split_name, split_data in splits.items():
        class_dist = split_data['y'].value_counts().sort_index()
        print(f"   {split_name.upper()} SET:")
        print(f"      📏 Size: {len(split_data['y']):,} pixels")
        for class_id, count in class_dist.items():
            percentage = (count / len(split_data['y'])) * 100
            land_use = get_land_use_name(int(class_id))
            print(f"      🌿 Class {int(class_id)} ({land_use}): {count:,} ({percentage:.1f}%)")

    return splits


def save_ml_datasets_with_coordinates(splits, feature_columns, output_prefix="step5_ml_ready"):
    """
    Save ML datasets with coordinate information preserved

    Args:
        splits (dict): Dictionary containing train/val/test splits
        feature_columns (list): List of feature column names
        output_prefix (str): Prefix for output filenames

    Returns:
        dict: Dictionary of saved file paths
    """

    print(f"\n💾 Saving ML datasets with coordinate preservation...")

    saved_files = {}

    # 1. Save individual splits (for ML training)
    for split_name, split_data in splits.items():
        # Features only (for ML training)
        features_file = os.path.join("output", f"{output_prefix}_{split_name}_features.csv")
        split_data['X'].to_csv(features_file, index=False)
        saved_files[f'{split_name}_features'] = features_file

        # Target only
        target_file = os.path.join("output", f"{output_prefix}_{split_name}_target.csv")
        split_data['y'].to_csv(target_file, index=False, header=['target_class'])
        saved_files[f'{split_name}_target'] = target_file

        # Coordinates (for result matching)
        coord_file = os.path.join("output", f"{output_prefix}_{split_name}_coordinates.csv")
        split_data['coordinates'].to_csv(coord_file, index=False)
        saved_files[f'{split_name}_coordinates'] = coord_file

        # Complete dataset (features + target + coordinates)
        complete_data = pd.concat([
            split_data['coordinates'],
            split_data['X'],
            split_data['y'].to_frame('target_class')
        ], axis=1)

        complete_file = os.path.join("output", f"{output_prefix}_{split_name}_complete.csv")
        complete_data.to_csv(complete_file, index=False)
        saved_files[f'{split_name}_complete'] = complete_file

        print(f"   ✅ {split_name.upper()} set saved:")
        print(f"      🔧 Features: {features_file}")
        print(f"      🎯 Target: {target_file}")
        print(f"      📍 Coordinates: {coord_file}")
        print(f"      📋 Complete: {complete_file}")

    # 2. Save feature information
    feature_info_file = os.path.join("output", f"{output_prefix}_feature_info.txt")
    with open(feature_info_file, 'w', encoding='utf-8') as f:
        f.write("# ML Feature Information\n")
        f.write(f"# Generated: {pd.Timestamp.now()}\n")
        f.write(f"# Total features: {len(feature_columns)}\n\n")

        f.write("ML Features (in order):\n")
        for i, feature in enumerate(feature_columns, 1):
            f.write(f"{i:2d}. {feature}\n")

    saved_files['feature_info'] = feature_info_file
    print(f"   📝 Feature info: {feature_info_file}")

    # 3. Save metadata
    metadata_file = os.path.join("output", f"{output_prefix}_metadata.txt")
    with open(metadata_file, 'w', encoding='utf-8') as f:
        f.write("# Sumatra Biomass Estimation ML Dataset Metadata\n")
        f.write(f"# Generated: {pd.Timestamp.now()}\n\n")

        f.write("Dataset Summary:\n")
        total_samples = sum(len(split_data['y']) for split_data in splits.values())
        f.write(f"  Total samples: {total_samples:,} pixels\n")
        f.write(f"  Total features: {len(feature_columns)}\n")
        f.write(f"  Number of classes: {len(splits['train']['y'].unique())}\n\n")

        f.write("Split Information:\n")
        for split_name, split_data in splits.items():
            percentage = (len(split_data['y']) / total_samples) * 100
            f.write(f"  {split_name.capitalize()}: {len(split_data['y']):,} pixels ({percentage:.1f}%)\n")

        f.write(f"\nClass Distribution (overall):\n")
        all_y = pd.concat([split_data['y'] for split_data in splits.values()])
        class_counts = all_y.value_counts().sort_index()
        for class_id, count in class_counts.items():
            percentage = (count / len(all_y)) * 100
            land_use = get_land_use_name(int(class_id))
            f.write(f"  Class {int(class_id)} ({land_use}): {count:,} ({percentage:.1f}%)\n")

        f.write(f"\nFile Structure:\n")
        f.write(f"  *_features.csv: Feature matrices (for ML training)\n")
        f.write(f"  *_target.csv: Target vectors\n")
        f.write(f"  *_coordinates.csv: Coordinate info (for result matching)\n")
        f.write(f"  *_complete.csv: Complete datasets (coordinates + features + target)\n")

    saved_files['metadata'] = metadata_file
    print(f"   📄 Metadata: {metadata_file}")

    return saved_files


def visualize_dataset_preparation(splits, save_dir=os.path.join("output","step5_visualizations")):
    """
    Create visualizations for dataset preparation results

    Args:
        splits (dict): Dictionary containing train/val/test splits
        save_dir (str): Directory to save visualizations
    """

    print(f"\n🎨 Creating dataset preparation visualizations...")
    os.makedirs(save_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))

    # 1. Split size comparison
    ax1 = axes[0, 0]
    split_sizes = [len(splits[split]['y']) for split in ['train', 'validation', 'test']]
    split_labels = ['Train', 'Validation', 'Test']
    colors = ['skyblue', 'lightcoral', 'lightgreen']

    bars = ax1.bar(split_labels, split_sizes, color=colors, alpha=0.7)
    ax1.set_title('📊 Dataset Split Sizes', fontweight='bold')
    ax1.set_ylabel('Number of Pixels')

    # Add value labels on bars
    for bar, size in zip(bars, split_sizes):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2., height + size * 0.01,
                 f'{size:,}', ha='center', va='bottom')

    # 2. Class distribution across splits
    ax2 = axes[0, 1]
    split_names = ['train', 'validation', 'test']
    all_classes = sorted(splits['train']['y'].unique())

    x = np.arange(len(all_classes))
    width = 0.25

    for i, split_name in enumerate(split_names):
        split_counts = splits[split_name]['y'].value_counts().reindex(all_classes, fill_value=0)
        ax2.bar(x + i * width, split_counts.values, width,
                label=split_name.capitalize(), alpha=0.7)

    ax2.set_title('🌿 Class Distribution Across Splits', fontweight='bold')
    ax2.set_xlabel('Land Use Class')
    ax2.set_ylabel('Number of Pixels')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([f'Class {int(c)}' for c in all_classes])
    ax2.legend()

    # 3. Overall class distribution pie chart
    ax3 = axes[1, 0]
    all_y = pd.concat([splits[split]['y'] for split in splits.keys()])
    class_counts = all_y.value_counts().sort_index()

    labels = [f"Class {int(c)}\n({get_land_use_name(int(c))})" for c in class_counts.index]
    colors_pie = plt.cm.Set3(np.linspace(0, 1, len(class_counts)))

    ax3.pie(class_counts.values, labels=labels, autopct='%1.1f%%',
            colors=colors_pie, startangle=90)
    ax3.set_title('🎯 Overall Class Distribution', fontweight='bold')

    # 4. Dataset summary text
    ax4 = axes[1, 1]
    ax4.axis('off')

    total_pixels = sum(len(splits[split]['y']) for split in splits.keys())
    num_features = splits['train']['X'].shape[1]
    num_classes = len(all_classes)

    summary_text = f"""
📊 Sumatra Biomass Estimation Dataset
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

📈 Dataset Scale:
   • Total pixels: {total_pixels:,}
   • ML features: {num_features}
   • Land use classes: {num_classes}

🔄 Data Splits:
   • Train: {len(splits['train']['y']):,} ({len(splits['train']['y']) / total_pixels * 100:.1f}%)
   • Validation: {len(splits['validation']['y']):,} ({len(splits['validation']['y']) / total_pixels * 100:.1f}%)
   • Test: {len(splits['test']['y']):,} ({len(splits['test']['y']) / total_pixels * 100:.1f}%)

🌿 Main Land Uses:
   • Oil palm: {(all_y == 1).sum():,} pixels
   • Shrubland: {(all_y == 3).sum():,} pixels  
   • Rubber: {(all_y == 6).sum():,} pixels

✅ Ready for ML Training!
    """

    ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace')

    plt.suptitle('🎯 Step 5: ML Dataset Preparation Complete\nSumatra Biomass Estimation Project',
                 fontsize=14, fontweight='bold')
    plt.tight_layout()

    # Save visualization
    viz_path = os.path.join(save_dir, "dataset_preparation_summary.png")
    plt.savefig(viz_path, dpi=200, bbox_inches='tight')
    plt.show()

    print(f"   ✅ Visualization saved: {viz_path}")


def step5_complete_pipeline(input_file=None):
    """
    Complete Step 5 pipeline for ML dataset preparation

    Args:
        input_file (str): Path to step4 output file (auto-detect if None)

    Returns:
        dict: Dictionary containing all preparation results
    """

    print("🚀 Step 5: Complete ML Dataset Preparation Pipeline")
    print("🌿 Sumatra Biomass Estimation Project")
    print("=" * 70)

    # 1. Load step4 feature dataset
    df = load_step4_features(input_file)
    if df is None:
        return None

    # 2. Analyze class distribution
    class_counts = analyze_class_distribution(df)

    # 3. Identify column types
    column_info = identify_columns_by_type(df)

    # 4. Prepare coordinate information (preserve for later matching)
    coordinate_info = prepare_coordinate_info(
        df,
        column_info['coordinate_columns'],
        column_info['target_column']
    )

    # 5. Create ML feature matrix and target vector
    X, y = create_ml_features_and_target(
        df,
        column_info['feature_columns'],
        column_info['target_column']
    )

    # 6. Perform train/validation/test split
    splits = perform_train_validation_test_split(X, y, coordinate_info)

    # 7. Save datasets with coordinate preservation
    saved_files = save_ml_datasets_with_coordinates(splits, column_info['feature_columns'])

    # 8. Create visualizations
    visualize_dataset_preparation(splits)

    # 9. Summary report
    print(f"\n" + "=" * 70)
    print(f"🎉 Step 5 Complete! ML Dataset Preparation Successful!")
    print(f"=" * 70)

    print(f"✅ Achievements:")
    print(f"   1. ✅ Loaded {len(df):,} pixels with {len(df.columns)} original features")
    print(f"   2. ✅ Identified {len(column_info['feature_columns'])} ML-ready features")
    print(f"   3. ✅ Preserved coordinate information for result matching")
    print(f"   4. ✅ Created stratified train/validation/test splits")
    print(f"   5. ✅ Saved datasets in multiple formats for flexibility")
    print(f"   6. ✅ Generated comprehensive visualizations and metadata")

    print(f"\n📁 Key Output Files:")
    print(f"   🔧 Training features: step5_ml_ready_train_features.csv")
    print(f"   🎯 Training target: step5_ml_ready_train_target.csv")
    print(f"   📍 Coordinate info: step5_ml_ready_*_coordinates.csv")
    print(f"   📋 Complete datasets: step5_ml_ready_*_complete.csv")

    print(f"\n🌿 Sumatra-Specific Insights:")
    print(f"   🔸 Main land uses: Oil palm, Shrubland, Rubber plantations")
    print(f"   🔸 RGB-based features: Effective without NIR band")
    print(f"   🔸 Texture features: Distinguish natural vs plantation forests")
    print(f"   🔸 Spatial preservation: Coordinates saved for result validation")

    print(f"\n🚀 Next Steps:")
    print(f"   🤖 Ready for machine learning model training")
    print(f"   📊 Recommended: Random Forest, XGBoost, or SVM")
    print(f"   🔍 Use coordinate files to validate predictions spatially")
    print(f"   📈 Analyze feature importance for biomass estimation")

    return {
        'original_data': df,
        'splits': splits,
        'column_info': column_info,
        'coordinate_info': coordinate_info,
        'class_counts': class_counts,
        'saved_files': saved_files
    }


# =============================================================================
# Main Execution
# =============================================================================

if __name__ == "__main__":
    print("🎯 Step 5: ML Dataset Preparation")
    print("✨ Sumatra Biomass Estimation Project")

    try:
        # Execute complete Step 5 pipeline
        results = step5_complete_pipeline()

        if results is not None:
            print(f"\n🎊 Step 5 Successfully Completed!")
            print(f"   🌿 Sumatra biomass estimation ML dataset ready!")
            print(f"   🚀 You can now proceed with machine learning model training!")

        else:
            print(f"\n❌ Step 5 failed. Please check the error messages above.")

    except Exception as e:
        print(f"❌ ERROR during Step 5 execution: {str(e)}")
        print(f"\n💡 Troubleshooting:")
        print(f"   1. Ensure step4.py completed successfully")
        print(f"   2. Check that input files exist and are accessible")
        print(f"   3. Verify sufficient memory and disk space")
        print(f"   4. Check file permissions in current directory")