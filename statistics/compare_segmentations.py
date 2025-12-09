#!/usr/bin/env python3
import os
import argparse
import nibabel as nib
import numpy as np
import sys
from concurrent.futures import ProcessPoolExecutor

def process_single_pair(file_a_path, file_b_path, output_path):
    try:
        # print(f"Processing {os.path.basename(file_a_path)}...")
        img_a = nib.load(file_a_path)
        data_a = img_a.get_fdata().astype(int)
        
        img_b = nib.load(file_b_path)
        data_b = img_b.get_fdata().astype(int)
        
        if data_a.shape != data_b.shape:
            print(f"Error: Shapes do not match for {file_a_path}. A: {data_a.shape}, B: {data_b.shape}")
            return

        # CPU Processing (Numpy)
        output_data = np.zeros_like(data_a)
        unique_labels = sorted(list(set(np.unique(data_a)) | set(np.unique(data_b))))
        if 0 in unique_labels:
            unique_labels.remove(0)
        
        for label in unique_labels:
            mask_a = (data_a == label)
            mask_b = (data_b == label)
            
            val_both = (label - 1) * 100 + 11
            val_only_a = (label - 1) * 100 + 10
            val_only_b = (label - 1) * 100 + 1
            
            output_data[mask_a & mask_b] = val_both
            output_data[mask_a & ~mask_b] = val_only_a
            output_data[~mask_a & mask_b] = val_only_b

        # Save result
        new_img = nib.Nifti1Image(output_data.astype(np.int32), img_a.affine, img_a.header)
        nib.save(new_img, output_path)
        print(f"Saved: {output_path}")
        
    except Exception as e:
        print(f"Error processing {file_a_path}: {e}")
        import traceback
        traceback.print_exc()

def compare_segmentations(input_a, input_b, output_dir, workers=1):
    # Check if inputs are directories
    if os.path.isdir(input_a) and os.path.isdir(input_b):
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"Created output directory: {output_dir}")
            
        files_a = [f for f in os.listdir(input_a) if f.endswith('.nii.gz')]
        tasks = []
        
        print(f"Starting processing with {workers} workers...")
        
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for f in files_a:
                    file_a_path = os.path.join(input_a, f)
                    file_b_path = os.path.join(input_b, f)
                    output_path = os.path.join(output_dir, f)
                    
                    if os.path.exists(file_b_path):
                        tasks.append(executor.submit(process_single_pair, file_a_path, file_b_path, output_path))
                    else:
                        print(f"Warning: File {f} not found in {input_b}")
                
                # Wait for all tasks
                for future in tasks:
                    future.result()
        else:
            # Sequential execution
            for f in files_a:
                file_a_path = os.path.join(input_a, f)
                file_b_path = os.path.join(input_b, f)
                output_path = os.path.join(output_dir, f)
                
                if os.path.exists(file_b_path):
                    process_single_pair(file_a_path, file_b_path, output_path)
                else:
                    print(f"Warning: File {f} not found in {input_b}")
                
    elif os.path.isfile(input_a) and os.path.isfile(input_b):
        # Single file mode
        if output_dir.endswith('/') or os.path.isdir(output_dir):
             if not os.path.exists(output_dir):
                 os.makedirs(output_dir)
             output_path = os.path.join(output_dir, os.path.basename(input_a))
        else:
             output_path = output_dir
             
        process_single_pair(input_a, input_b, output_path)
    else:
        print("Error: Inputs must be both files or both directories.")
        sys.exit(1)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare two segmentation NIfTI files or directories.")
    parser.add_argument("input_a", help="Path to the first segmentation file or directory (A)")
    parser.add_argument("input_b", help="Path to the second segmentation file or directory (B)")
    parser.add_argument("output", help="Path to the output NIfTI file or directory")
    parser.add_argument("--workers", "-w", type=int, default=1, help="Number of parallel workers (default: 1)")
    
    args = parser.parse_args()
    
    compare_segmentations(args.input_a, args.input_b, args.output, args.workers)
