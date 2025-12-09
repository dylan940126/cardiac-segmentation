import os
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from tqdm import tqdm
import glob

def analyze_calcification_hu(dataset_path, label_id=1):
    """
    Analyzes HU values of voxels corresponding to a specific label in the Ground Truth.
    """
    images_dir = os.path.join(dataset_path, "imagesTr")
    labels_dir = os.path.join(dataset_path, "labelsTr")
    
    if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
        print(f"Error: Directory not found. Please check {dataset_path}")
        return

    # Get list of training images
    image_files = sorted(glob.glob(os.path.join(images_dir, "*.nii.gz")))
    
    all_calc_hu_values = []
    
    print(f"Analyzing dataset: {dataset_path}")
    print(f"Target Label ID: {label_id}")
    print(f"Found {len(image_files)} images.")

    for img_path in tqdm(image_files):
        # Infer label path (nnU-Net convention: image has _0000, label does not)
        basename = os.path.basename(img_path)
        if "_0000.nii.gz" in basename:
            label_name = basename.replace("_0000.nii.gz", ".nii.gz")
        else:
            label_name = basename # Fallback if not following _0000 convention strictly
            
        label_path = os.path.join(labels_dir, label_name)
        
        if not os.path.exists(label_path):
            print(f"Warning: Label not found for {basename}, skipping...")
            continue
            
        # Load Image and Label
        img_nii = nib.load(img_path)
        lbl_nii = nib.load(label_path)
        
        img_data = img_nii.get_fdata()
        lbl_data = lbl_nii.get_fdata()
        
        # Ensure shapes match
        if img_data.shape != lbl_data.shape:
            print(f"Warning: Shape mismatch for {basename} (Image: {img_data.shape}, Label: {lbl_data.shape}). Skipping...")
            continue
            
        # Extract HU values where label matches
        calc_voxels = img_data[lbl_data == label_id]
        
        if len(calc_voxels) > 0:
            all_calc_hu_values.append(calc_voxels)
            
    if not all_calc_hu_values:
        print("No calcification voxels found in the dataset.")
        return

    # Concatenate all values
    all_calc_hu_values = np.concatenate(all_calc_hu_values)
    
    # Calculate Statistics
    mean_hu = np.mean(all_calc_hu_values)
    std_hu = np.std(all_calc_hu_values)
    min_hu = np.min(all_calc_hu_values)
    max_hu = np.max(all_calc_hu_values)
    median_hu = np.median(all_calc_hu_values)
    p05 = np.percentile(all_calc_hu_values, 5)
    p95 = np.percentile(all_calc_hu_values, 95)
    
    print("\n" + "="*30)
    print("Calcification HU Statistics")
    print("="*30)
    print(f"Total Voxels: {len(all_calc_hu_values)}")
    print(f"Mean HU: {mean_hu:.2f}")
    print(f"Std Dev: {std_hu:.2f}")
    print(f"Min HU: {min_hu:.2f}")
    print(f"Max HU: {max_hu:.2f}")
    print(f"Median HU: {median_hu:.2f}")
    print(f"5th Percentile: {p05:.2f}")
    print(f"95th Percentile: {p95:.2f}")
    print("="*30)
    
    # Plot Histogram
    plt.figure(figsize=(10, 6))
    plt.hist(all_calc_hu_values, bins=100, color='orange', alpha=0.7, edgecolor='black')
    plt.title(f"Histogram of Calcification HU Values\n(Mean: {mean_hu:.1f}, Std: {std_hu:.1f})")
    plt.xlabel("Hounsfield Units (HU)")
    plt.ylabel("Frequency")
    plt.grid(True, alpha=0.3)
    
    output_plot = "calcification_hu_histogram.png"
    plt.savefig(output_plot)
    print(f"\nHistogram saved to {output_plot}")

if __name__ == "__main__":
    # Configuration
    # Change this path to your target dataset
    # Example: /nfs/home/dylan0126/project1/nnUNet_raw/Dataset004_CalcificationOnly
    dataset_root = "/nfs/home/dylan0126/project1/nnUNet_raw/Dataset004_CalcificationOnly" 
    
    # Label ID for calcification (usually 1)
    target_label = 1
    
    analyze_calcification_hu(dataset_root, target_label)
