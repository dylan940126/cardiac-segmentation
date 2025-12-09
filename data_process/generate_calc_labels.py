import os
import argparse
import numpy as np
import nibabel as nib
import glob
from tqdm import tqdm
from scipy.spatial import ConvexHull, Delaunay
from scipy.ndimage import label, generate_binary_structure
from multiprocessing import Pool, cpu_count

def process_case(args):
    """
    Processes a single case:
    1. Finds Valve Convex Hull.
    2. Thresholds CT (800-1450 HU) within Hull.
    3. Filters connected components (>30 voxels).
    4. Checks connectivity to Valve Mask.
    5. Excludes high-confidence valve regions (if probability map provided).
    6. Saves new mask with Label 3 (Calcification).
    """
    ct_path, mask_path, prob_path, output_dir, valve_label_id, calc_label_id = args
    case_id = os.path.basename(ct_path).replace("_0000.nii.gz", "").replace(".nii.gz", "")
    
    try:
        # Load Data
        ct_nii = nib.load(ct_path)
        mask_nii = nib.load(mask_path)
        
        ct_data = ct_nii.get_fdata()
        mask_data = mask_nii.get_fdata()
        
        # Initialize output with original data to preserve all labels
        new_mask_data = mask_data.copy()
        status_msg = "No Valve Found (Saved Original)"
        
        # Load Probability Map if available
        prob_data = None
        if prob_path and os.path.exists(prob_path):
            try:
                # Assuming prob map is .npz from nnU-Net
                # Format: 'probabilities' key, shape (C, Z, Y, X) or (C, X, Y, Z) depending on version
                # Usually (C, Z, Y, X) for 3D
                npz_content = np.load(prob_path)
                if 'probabilities' in npz_content:
                    prob_data = npz_content['probabilities']
                    
                    # Shape Check
                    # prob_data is usually (C, Z, Y, X) or (Z, Y, X, C)
                    # ct_data is (Z, Y, X)
                    
                    # Try to detect channel dimension
                    prob_shape = prob_data.shape
                    ct_shape = ct_data.shape
                    
                    matches_shape = False
                    channel_first = True
                    
                    if prob_shape[1:] == ct_shape: # (C, Z, Y, X)
                        matches_shape = True
                        channel_first = True
                    elif prob_shape[:-1] == ct_shape: # (Z, Y, X, C)
                        matches_shape = True
                        channel_first = False
                    
                    if not matches_shape:
                        print(f"[{case_id}] Warning: Prob map shape {prob_shape} does not match CT shape {ct_shape}. Skipping prob filter.")
                        prob_data = None
                    else:
                        # Normalize to (C, Z, Y, X) for easier slicing later if needed, 
                        # but we handle slicing dynamically below
                        pass

            except Exception as e:
                print(f"[{case_id}] Error loading prob map: {e}")
                prob_data = None

        # 1. Get Valve Coordinates & BBox
        valve_mask = (mask_data == valve_label_id)
        valve_coords = np.argwhere(valve_mask)
        
        if valve_coords.size > 0:
            min_c = valve_coords.min(axis=0)
            max_c = valve_coords.max(axis=0) + 1
            
            # Crop to BBox (Optimization)
            # Add padding to ensure connectivity check works at boundaries
            pad = 2
            min_c = np.maximum(min_c - pad, 0)
            max_c = np.minimum(max_c + pad, ct_data.shape)
            
            ct_crop = ct_data[min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2]]
            mask_crop = mask_data[min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2]]
            valve_mask_crop = (mask_crop == valve_label_id)
            
            # 2. Convex Hull Masking
            valve_coords_rel = np.argwhere(valve_mask_crop)
            
            if len(valve_coords_rel) < 4:
                hull_mask = np.ones(ct_crop.shape, dtype=bool) # Fallback
            else:
                try:
                    hull = ConvexHull(valve_coords_rel)
                    hull_vertices = valve_coords_rel[hull.vertices]
                    tri = Delaunay(hull_vertices)
                    
                    grid_shape = ct_crop.shape
                    grid_coords = np.indices(grid_shape).reshape(3, -1).T
                    
                    in_hull_mask_flat = tri.find_simplex(grid_coords) >= 0
                    hull_mask = in_hull_mask_flat.reshape(grid_shape)
                except:
                    hull_mask = np.ones(ct_crop.shape, dtype=bool)

            # 3. Thresholding (800 - 1500 HU)
            calc_candidates = (ct_crop >= 800) & (ct_crop <= 1500) & hull_mask
            
            # 4. Connected Components Analysis
            structure = generate_binary_structure(3, 1) # 6-connectivity
            labeled_array, num_features = label(calc_candidates, structure=structure)
            
            final_calc_mask = np.zeros_like(calc_candidates, dtype=bool)
            
            for i in range(1, num_features + 1):
                component_mask = (labeled_array == i)
                
                # Size Filter (> 30 voxels)
                if np.sum(component_mask) <= 30:
                    continue
                    
                # Connectivity to Valve Check
                # Dilate component by 1 voxel and check overlap with valve
                # Or check if any voxel is adjacent to valve
                # Fast way: binary_dilation
                from scipy.ndimage import binary_dilation
                dilated_component = binary_dilation(component_mask, structure=structure)
                if not np.any(dilated_component & valve_mask_crop):
                    continue
                    
                # 5. High Confidence Valve Exclusion
                # If prob_data is available, check if this component overlaps with high prob valve
                if prob_data is not None:
                    try:
                        # Determine slicing based on shape detected earlier
                        # We need to extract the crop corresponding to min_c:max_c
                        
                        if prob_data.shape[1:] == ct_data.shape: # (C, Z, Y, X)
                             prob_crop = prob_data[valve_label_id, min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2]]
                        elif prob_data.shape[:-1] == ct_data.shape: # (Z, Y, X, C)
                             prob_crop = prob_data[min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2], valve_label_id]
                        else:
                            # Should have been caught by shape check, but just in case
                            continue
                        
                        # Check if any voxel in component has valve prob > 0.85
                        # component_mask is within the crop coordinates
                        if np.any(prob_crop > 0.85):
                            continue
                    except Exception as e:
                        # print(f"[{case_id}] Prob filter error: {e}")
                        pass # Skip check if prob map fails
                else:
                    # If NO prob map is provided, we trust the HU threshold (800+)
                    # Since HU > 800 is likely calcification (not soft tissue valve),
                    # we allow it to overwrite the valve mask.
                    pass

                # If passed all checks, add to final mask
                final_calc_mask |= component_mask

            # 6. Save Result
            # Place crop back into full volume
            # Only update where we found calcification
            # Be careful with indices
            full_calc_mask = np.zeros_like(mask_data, dtype=bool)
            full_calc_mask[min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2]] = final_calc_mask
            
            # Protect other labels: Only overwrite Background (0) or Valve (valve_label_id)
            # This ensures we don't overwrite other structures (Label 1, 4, etc.)
            safe_to_overwrite = (mask_data == 0) | (mask_data == valve_label_id)
            full_calc_mask = full_calc_mask & safe_to_overwrite
            
            # Assign Label 3
            new_mask_data[full_calc_mask] = calc_label_id
            status_msg = f"Saved with {np.sum(full_calc_mask)} calc voxels"
        
        # Save (Always save)
        output_filename = os.path.basename(mask_path)
        output_path = os.path.join(output_dir, output_filename)
        
        new_mask_nii = nib.Nifti1Image(new_mask_data, mask_nii.affine, mask_nii.header)
        nib.save(new_mask_nii, output_path)
        
        return f"[{case_id}] {status_msg}"

    except Exception as e:
        return f"[{case_id}] Error: {str(e)}"

def main():
    parser = argparse.ArgumentParser(description="Generate Calcification Labels (Label 3)")
    parser.add_argument("--ct_folder", required=True)
    parser.add_argument("--mask_folder", required=True)
    parser.add_argument("--prob_folder", help="Folder containing .npz probability maps (optional)")
    parser.add_argument("--output_folder", required=True)
    parser.add_argument("--valve_label", type=int, default=2)
    parser.add_argument("--calc_label", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(8, cpu_count()))
    
    args = parser.parse_args()
    
    os.makedirs(args.output_folder, exist_ok=True)
    
    ct_files = sorted(glob.glob(os.path.join(args.ct_folder, "*.nii.gz")))
    
    tasks = []
    for ct_path in ct_files:
        basename = os.path.basename(ct_path)
        
        # Match Mask
        # Validation case: CT has _0000, Mask does NOT have _0000
        # Inference case: CT has _0000, Mask might have _0000 (depending on pipeline)
        
        mask_name_no_suffix = basename.replace("_0000.nii.gz", ".nii.gz")
        mask_name_with_suffix = basename
        
        if os.path.exists(os.path.join(args.mask_folder, mask_name_no_suffix)):
            mask_path = os.path.join(args.mask_folder, mask_name_no_suffix)
            mask_filename = mask_name_no_suffix
        elif os.path.exists(os.path.join(args.mask_folder, mask_name_with_suffix)):
            mask_path = os.path.join(args.mask_folder, mask_name_with_suffix)
            mask_filename = mask_name_with_suffix
        else:
            continue
            
        # Match Prob Map (Optional)
        # Logic: Look in the SAME folder as mask first, then args.prob_folder
        # Prob map usually named case.npz
        prob_path = None
        prob_name = mask_filename.replace(".nii.gz", ".npz")
        
        # 1. Check in mask folder (Priority)
        if os.path.exists(os.path.join(args.mask_folder, prob_name)):
            prob_path = os.path.join(args.mask_folder, prob_name)
        # 2. Check in separate prob folder if provided
        elif args.prob_folder and os.path.exists(os.path.join(args.prob_folder, prob_name)):
            prob_path = os.path.join(args.prob_folder, prob_name)
        
        tasks.append((ct_path, mask_path, prob_path, args.output_folder, args.valve_label, args.calc_label))
    
    print(f"Processing {len(tasks)} cases with {args.workers} workers...")
    
    with Pool(processes=args.workers) as pool:
        for res in tqdm(pool.imap_unordered(process_case, tasks), total=len(tasks)):
            # print(res) # Optional: print status
            pass
            
    print(f"Done. Results saved to {args.output_folder}")

if __name__ == "__main__":
    main()
