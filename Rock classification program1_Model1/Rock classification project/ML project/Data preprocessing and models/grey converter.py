import os
from PIL import Image

def convert_images_to_grayscale(input_dir, output_dir):
    """
    Recursively converts all images found in the input directory (and its subfolders) 
    to grayscale and saves them to the output directory, maintaining the 
    subfolder structure (e.g., /train/minerals).

    Args:
        input_dir (str): The path to the folder (e.g., 'train') containing class subfolders.
        output_dir (str): The path where the converted grayscale structure will be saved.
    """
    # Create the base output directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created base output directory: {output_dir}")

    # List of common image extensions to look for
    valid_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.tiff')
    
    converted_count = 0
    
    # Iterate through all folders and files recursively (os.walk)
    for root, _, files in os.walk(input_dir):
        # Determine the relative path from the input directory to the current folder (root)
        # This preserves the class structure in the output folder (e.g., 'minerals')
        relative_path = os.path.relpath(root, input_dir)
        current_output_dir = os.path.join(output_dir, relative_path)
        
        # Ensure the corresponding output folder structure exists
        if not os.path.exists(current_output_dir):
            os.makedirs(current_output_dir)
            
        for filename in files:
            if filename.lower().endswith(valid_extensions):
                input_filepath = os.path.join(root, filename)
                # We save the grayscale file with the original name in the new location
                output_filepath = os.path.join(current_output_dir, filename) 
                
                try:
                    # 1. Open the image
                    with Image.open(input_filepath) as img:
                        
                        # 2. Convert the image to grayscale (L mode)
                        grayscale_img = img.convert('L')
                        
                        # 3. Save the converted image in the new folder structure
                        grayscale_img.save(output_filepath)
                        converted_count += 1
                        print(f"Converted: {relative_path}/{filename}")

                except Exception as e:
                    print(f"Error processing {input_filepath}: {e}")

    if converted_count > 0:
        print(f"\n--- Conversion Complete ---")
        print(f"Processed {converted_count} images.")
        print(f"Grayscale folder structure saved to: {os.path.abspath(output_dir)}")
    else:
        print("\n--- No Images Found ---")
        print(f"Please check that your images are in subfolders within the '{input_dir}' folder.")

# --- Configuration ---
# IMPORTANT: Use the path to your 'train' or 'test' folder as the INPUT_FOLDER
INPUT_FOLDER = 'mineral_images' # Replace with your actual path (e.g., 'C:\rock_data\train')
OUTPUT_FOLDER = 'mineral_images_grayscale'

if __name__ == '__main__':
    # Using the defined folders directly, assuming script runs from a location
    # that can see these folders, or you should provide absolute paths above.
    input_path = "C:\ML project\cleaned data2"
    output_path = "C:\ML project\Grey data"
    
    print(f"Looking for images in subdirectories of: {input_path}")
    
    convert_images_to_grayscale(input_path, output_path)