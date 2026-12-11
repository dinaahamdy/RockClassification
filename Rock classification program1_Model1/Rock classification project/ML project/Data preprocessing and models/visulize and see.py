import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
import os
import random

# --- CONFIGURATION ---
model_path = r"C:\ML project\weightedV3normal_more_epochs.keras"
test_ds = r"C:\ML project\cleaned data\test"
test_ds2 = keras.utils.image_dataset_from_directory(
    test_ds,
    image_size=(224, 224),
    batch_size=32,
    shuffle=False,
    label_mode='categorical'

)
IMAGE_SIZE = (224, 224)
CLASS_NAMES = ['igneous rocks', 'metamorphic rocks', 'minerals', 'sedimentary rocks']
# ---------------------

def load_and_preprocess_image(filepath, target_size):
    """Loads an image and prepares it for the model."""
    try:
        # Load image
        img = tf.keras.utils.load_img(filepath, target_size=target_size)
        img_array = tf.keras.utils.img_to_array(img)
        
        # --- CRITICAL FIX 1: DO NOT DIVIDE BY 255 ---
        # Your model has layers.Rescaling(1./255) inside it.
        # We leave the values as 0-255 here.
        
        # Expand dimensions to create a batch of 1 image (1, 224, 224, 3)
        img_array = np.expand_dims(img_array, axis=0)
        
        return img_array, img
    except Exception as e:
        print(f"Error loading {filepath}: {e}")
        return None, None

def get_random_test_images(root_dir, num_samples=6):
    """Randomly selects images from the test subfolders."""
    all_filepaths = []
    
    for class_name in os.listdir(root_dir):
        class_path = os.path.join(root_dir, class_name)
        if os.path.isdir(class_path):
            image_files = [os.path.join(class_path, f) for f in os.listdir(class_path) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
            all_filepaths.extend(image_files)

    if len(all_filepaths) < num_samples:
        samples = all_filepaths
    else:
        samples = random.sample(all_filepaths, num_samples)
        
    sample_data = []
    for filepath in samples:
        true_label = os.path.basename(os.path.dirname(filepath))
        sample_data.append((filepath, true_label))

    return sample_data

def visualize_predictions(model, image_data):
    """Processes images, makes predictions, and plots the results."""
    num_images = len(image_data)
    # Adjust grid size dynamically
    cols = 5
    rows = (num_images // cols) + (1 if num_images % cols > 0 else 0)
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 3.5 * rows))
    if num_images > 1:
        axes = axes.flatten()
    else:
        axes = [axes] # Handle single image case
    
    for i, (filepath, true_label) in enumerate(image_data):
        img_tensor, original_img = load_and_preprocess_image(filepath, IMAGE_SIZE)
        
        if img_tensor is None:
            continue
            
        # MAKE PREDICTION
        predictions = model.predict(img_tensor, verbose=0)
        
        predictions_prob = predictions[0] 
        
        # GET PREDICTED CLASS AND CONFIDENCE
        predicted_class_index = np.argmax(predictions_prob)
        predicted_class = CLASS_NAMES[predicted_class_index]
        confidence = np.max(predictions_prob) * 100  
        
        color = 'green' if predicted_class == true_label else 'red'
        
        ax = axes[i]
        ax.imshow(original_img)
        ax.axis('off')
        
        title_text = f"True: {true_label}\nPred: {predicted_class}\nConf: {confidence:.1f}%"
        ax.set_title(title_text, color=color, fontsize=10, fontweight='bold')
    
    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # 1. Load the model
    try:
        model = keras.models.load_model(model_path)
        print(f"Successfully loaded model from: {model_path}")
    except Exception as e:
        print(f"ERROR: Could not load model. {e}")
        exit() 

    # 2. Get random images
    test_samples = get_random_test_images(test_ds, num_samples=10)
    
    if not test_samples:
        print("ERROR: No images found.")
        exit()

    # 3. Visualize
    visualize_predictions(model, test_samples)
    test_loss, test_acc = model.evaluate(test_ds2, verbose=1)
    print(f"Test Accuracy: {test_acc:.4f}")