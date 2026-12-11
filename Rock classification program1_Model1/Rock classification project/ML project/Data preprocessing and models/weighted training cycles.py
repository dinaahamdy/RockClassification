import numpy as np
import keras
import tensorflow as tf
from sklearn.utils import compute_class_weight
import json

# --- CONFIGURATION MATCHING PREVIOUS RUN ---
# Assuming the last saved model was VRAM-optimized (1-channel, mixed_float16, One-Hot)
tf.keras.mixed_precision.set_global_policy('mixed_float16') 

image_size = (224, 224)
batch_size = 6
num_classes = 4 
epochs = 20  # Additional epochs to run
model_path = "histogramV2.keras" # Load the optimized model

# --- 1. DATA LOADING (MUST MATCH MODEL'S EXPECTATION) ---
# We must load as grayscale (1-channel) and use One-Hot mapping.

print("--- Loading and Mapping Datasets ---")

# Temporary dataset to get sparse labels for class weight calculation
temp_ds_for_weights = keras.utils.image_dataset_from_directory(
    r"C:\ML project\Histogram equalization data\train", # USE YOUR GRAYSCALE PATH
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False 
)

# Training dataset with correct 1-channel mode
train_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\Histogram equalization data\train",
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True
)

# Test dataset with correct 1-channel mode
test_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\Histogram equalization data\test",
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False
)

# CRITICAL FIX: Map labels to One-Hot format (REQUIRED by CategoricalCrossentropy loss)
def map_to_one_hot(image, label):
    return image, tf.one_hot(label, depth=num_classes)

train_ds = train_ds.map(map_to_one_hot)
test_ds = test_ds.map(map_to_one_hot)


# --- 2. RECALCULATE CLASS WEIGHTS (CRITICAL FIX) ---

print("\n--- Recalculating Class Weights ---")
train_labels = []
for _, labels in temp_ds_for_weights:
    train_labels.append(labels.numpy())

all_labels = np.concatenate(train_labels)
unique_classes = np.unique(all_labels)
weights = compute_class_weight(
    class_weight='balanced', 
    classes=unique_classes, 
    y=all_labels 
)
class_weights_dict = dict(enumerate(weights))
print("Calculated Class Weights (index: weight): ")
print(class_weights_dict)


# --- 3. LOAD MODEL & CONTINUE TRAINING ---

print("\n--- Loading Model and Continuing Training ---")
try:
    model = keras.models.load_model(model_path)
except Exception as e:
    print(f"Error loading model from {model_path}. Ensure the path is correct and the file exists.")
    print(f"Error details: {e}")
    exit()


# CRITICAL FIX: Include class_weight in the fit call
history = model.fit(
    train_ds,
    epochs=epochs, 
    verbose=1, 
    class_weight=class_weights_dict # <-- FIX 1: Re-introduced class weights
)

# --- 4. SAVE AND REPORT ---

# Save the model, overwriting the old one with the newly trained version
model.save(model_path) 
print(f"\nModel saved successfully to: {model_path}")

print("\nResults during continuation training:")
for i in range(epochs):
    epoch_loss = history.history['loss'][i]
    # Note: Accuracy is still being calculated on the One-Hot targets
    epoch_acc = history.history['accuracy'][i] 
    print(f"Epoch {i+1}: Loss={epoch_loss:.4f}, Accuracy={epoch_acc:.4f}")

# Evaluate the model
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"\nEvaluating model on test_ds data after continuation: ")
print(f"Loss: {test_loss:.4f}")
print(f"Accuracy: {test_acc:.4f}")



# Save history to JSON
history_dict = {
    'loss': history.history['loss'],
    'accuracy': history.history['accuracy'],
    'val_loss': history.history.get('val_loss', []),
    'val_accuracy': history.history.get('val_accuracy', [])
}

with open('training_history.json', 'w') as f:
    json.dump(history_dict, f)

# Later, load it with:
with open('training_history.json', 'r') as f:
    history_dict = json.load(f)

# ======== Plot Training & Validation Curves ========

import matplotlib.pyplot as plt
def tr_plot(history, start_epoch=0):

    # Extract metrics
    tacc = history.history['accuracy']
    vacc = history.history['val_accuracy']
    tloss = history.history['loss']
    vloss = history.history['val_loss']

    # Epoch numbers
    epochs = list(range(start_epoch + 1, start_epoch + len(tacc) + 1))

    # Best points
    best_loss_idx = np.argmin(vloss)
    best_acc_idx  = np.argmax(vacc)

    best_val_loss = vloss[best_loss_idx]
    best_val_acc  = vacc[best_acc_idx]

    plt.style.use('fivethirtyeight')
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    # ---- Loss Plot ----
    axes[0].plot(epochs, tloss, 'r', label='Training Loss')
    axes[0].plot(epochs, vloss, 'g', label='Validation Loss')
    axes[0].scatter(epochs[best_loss_idx], best_val_loss, s=150, c='blue',
                    label=f'Best Epoch = {epochs[best_loss_idx]}')
    axes[0].set_title('Training vs Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    # ---- Accuracy Plot ----
    axes[1].plot(epochs, tacc, 'r', label='Training Accuracy')
    axes[1].plot(epochs, vacc, 'g', label='Validation Accuracy')
    axes[1].scatter(epochs[best_acc_idx], best_val_acc, s=150, c='blue',
                    label=f'Best Epoch = {epochs[best_acc_idx]}')
    axes[1].set_title('Training vs Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

tr_plot(history, 0)