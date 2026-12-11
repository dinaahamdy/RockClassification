import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os
import random


model_path = r"C:\ML project\weighted_grayscale.keras" 
# Use raw string for Windows paths to avoid issues with backslashes
TEST_DATA_ROOT = r"C:\ML project\Grey data\test"


IMAGE_SIZE = (224, 224)


# (This is how Keras assigns labels: 0, 1, 2, 3...)
CLASS_NAMES = ['igneous rocks', 'metamorphic rocks', 'minerals', 'sedimentary rocks']
# --- END CONFIGURATION ---


def load_and_preprocess_image(filepath, target_size):
    """
    Loads an image, resizes it, converts it to grayscale, 
    and rescales pixel values to 0-1.
    """
    try:
        # CRITICAL FIX 1: Load image in grayscale (1 channel)
        img = tf.keras.utils.load_img(
            filepath, 
            target_size=target_size, 
            color_mode='grayscale' # <-- Ensures 1 channel
        )
        
        # Convert the image to a NumPy array (shape will be (224, 224))
        img_array = tf.keras.utils.img_to_array(img)
        
        # Rescale the image pixel values from 0-255 to 0-1
        img_array /= 255.0
        
        # CRITICAL FIX 2: Expand dimensions to create a batch of 1 image 
        # Shape: (1, 224, 224, 1) to match the model's expected input (Batch, H, W, Channels)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, img
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None, None


def get_random_test_images(root_dir, num_samples=6):
    """Randomly selects a specified number of images from the test subfolders."""
    all_filepaths = []
    
    # Iterate through each class folder
    for class_name in os.listdir(root_dir):
        class_path = os.path.join(root_dir, class_name)
        if os.path.isdir(class_path):
            # Get all image files in that class folder
            image_files = [os.path.join(class_path, f) for f in os.listdir(class_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            all_filepaths.extend(image_files)

    # Sample random images
    if len(all_filepaths) < num_samples:
        print(f"Warning: Only found {len(all_filepaths)} images, sampling all of them.")
        samples = all_filepaths
    else:
        samples = random.sample(all_filepaths, num_samples)
        
    # Create a list of (filepath, true_label) tuples
    sample_data = []
    for filepath in samples:
        # True label is the name of the parent folder
        true_label = os.path.basename(os.path.dirname(filepath))
        sample_data.append((filepath, true_label))

    return sample_data


def visualize_predictions(model, image_data):
    """Processes images, makes predictions, and plots the results."""
    num_images = len(image_data)
    fig, axes = plt.subplots(2, num_images // 2, figsize=(15, 7))
    axes = axes.flatten()
    
    for i, (filepath, true_label) in enumerate(image_data):
        # Load and preprocess the image
        img_tensor, original_img = load_and_preprocess_image(filepath, IMAGE_SIZE)
        
        if img_tensor is None:
            continue
    

            
        # Load and preprocess the image (now grayscale)
        img_tensor, original_img = load_and_preprocess_image(filepath, IMAGE_SIZE)
        
        if img_tensor is None:
            continue
            
        # MAKE PREDICTION (Outputs are logits)
        raw_predictions = model.predict(img_tensor, verbose=0)
        
        # CRITICAL: Apply Softmax to convert logits to probabilities
        predictions_prob = tf.nn.softmax(raw_predictions).numpy()
        
        # GET PREDICTED CLASS AND CONFIDENCE
        predicted_class_index = np.argmax(predictions_prob[0]) # Use the probability array
        predicted_class = CLASS_NAMES[predicted_class_index]
        confidence = np.max(predictions_prob) * 100 
        
        
        color = 'green' if predicted_class == true_label else 'red'
        
        ax = axes[i]
        # When plotting a 1-channel grayscale image, use cmap='gray' for proper visualization
        ax.imshow(original_img, cmap='gray') 
        ax.axis('off')
        
        # Create the title text
        title_text = f"True: {true_label}\nPred: {predicted_class}\nConf: {confidence:.1f}%"
        ax.set_title(title_text, color=color, fontsize=9, fontweight='bold')
        
    # Hide any unused subplots
    for j in range(i + 1, len(axes)):
        fig.delaxes(axes[j])
        
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    
    # 1. Load the model
    try:
        # Note: Since this model uses no mixed precision policy, we don't need to explicitly configure it, 
        # but loading the path with the r"" prefix is essential for Windows paths.
        model = keras.models.load_model(model_path)
        print(f"Successfully loaded model from: {model_path}")
    except Exception as e:
        print(f"ERROR: Could not load model. Ensure {model_path} exists.")
        print(f"Details: {e}")
        exit() 

    # 2. Get random images to test (Changed to use TEST_DATA_ROOT variable)
    test_samples = get_random_test_images(TEST_DATA_ROOT, num_samples=10)
    
    if not test_samples:
        print(f"ERROR: No images found in {TEST_DATA_ROOT}. Check your path and file structure.")
        exit()

    # 3. Run predictions and visualize
    visualize_predictions(model, test_samples)
    print("\nVisualization complete. Close the graph window to continue.")