import os

# --- CONFIGURATION ---
# IMPORTANT: Replace this path with the exact path to your 'train' folder.
# This is the directory that contains the subfolders (your rock classes).
TRAINING_DATA_ROOT = r"C:\ML project\cleaned data\train"
# --- END CONFIGURATION ---


def count_images_in_classes(root_dir):
    """
    Counts the number of images in each subdirectory (class folder) 
    within the specified root directory.
    """
    if not os.path.isdir(root_dir):
        print(f"ERROR: Directory not found at path: {root_dir}")
        return

    class_counts = {}
    total_files = 0

    print(f"--- Analyzing Folder Structure: {root_dir} ---")
    print("--------------------------------------------------")

    # List all entries in the root directory
    entries = os.listdir(root_dir)
    
    # Iterate through all subdirectories (which are your class names)
    for entry in entries:
        class_path = os.path.join(root_dir, entry)
        
        # Check if the entry is actually a directory
        if os.path.isdir(class_path):
            try:
                # Count files in the class directory
                file_count = len([name for name in os.listdir(class_path) if os.path.isfile(os.path.join(class_path, name))])
                
                class_counts[entry] = file_count
                total_files += file_count
                
                print(f"Class '{entry}': {file_count} images")

            except Exception as e:
                print(f"Could not read directory {entry}. Error: {e}")
    
    print("--------------------------------------------------")
    print(f"TOTAL IMAGES COUNTED: {total_files}")
    
    if class_counts:
        # Check for imbalance
        counts = list(class_counts.values())
        min_count = min(counts)
        max_count = max(counts)
        
        if max_count > min_count * 1.5:  # Imbalance threshold (e.g., more than 50% difference)
            print("\nWARNING: Significant Data Imbalance Detected!")
            print(f"Largest Class: {max_count} images")
            print(f"Smallest Class: {min_count} images")
            print("Recommendation: Downsample the largest class to match the smaller classes.")
        else:
            print("\nResult: Dataset appears reasonably balanced.")
            

if __name__ == "__main__":
    count_images_in_classes(TRAINING_DATA_ROOT)