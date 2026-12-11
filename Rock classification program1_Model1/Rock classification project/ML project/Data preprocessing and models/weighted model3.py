import keras
from keras import layers
import tensorflow as tf
import numpy as np
from sklearn.utils import compute_class_weight
from keras.callbacks import ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt
import os
import seaborn as sns 
from sklearn.metrics import confusion_matrix, classification_report 

# Sets the GPU to use 16-bit floats for heavy math (convolutions) 
# and 32-bit for stable variables. Reduces VRAM usage by ~50%.
tf.keras.mixed_precision.set_global_policy('mixed_float16')


# WARNING: If you get an OOM (Out of Memory) error, change this to (128, 128)
image_size = (224, 224) 
batch_size = 32
num_classes = 4
epochs = 20

# --- 2. DATA LOADING ---
train_dir = r"C:\ML project\cleaned data\train"
test_dir = r"C:\ML project\cleaned data\test"

# shuffle=True prevents the model from memorizing the order of classes (e.g., all Granites first)
train_ds = keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True 
)

# CRITICAL FIX: shuffle=False is required here.
# We need the images and labels to stay in fixed order to generate a correct Confusion Matrix later.
test_ds_raw = keras.utils.image_dataset_from_directory(
    test_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False 
)

# --- 3. PRE-PROCESSING ---
def map_to_one_hot(image, label):
    # Converts integer label '2' -> binary vector '[0, 0, 1, 0]'
    # Required for stability with Mixed Precision and CategoricalCrossentropy
    return image, tf.one_hot(label, depth=num_classes)

train_ds = train_ds.map(map_to_one_hot)
test_ds = test_ds_raw.map(map_to_one_hot) 

# --- 4. CLASS WEIGHTS ---
print("\n--- Calculating Class Weights ---")
# We load the training data once more (unshuffled) just to extract the label list
temp_ds = keras.utils.image_dataset_from_directory(
    train_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False
)

train_labels = []
for _, labels in temp_ds:
    train_labels.append(labels.numpy())

all_labels = np.concatenate(train_labels)
unique_classes = np.unique(all_labels)

# Calculates a penalty score for each class. 
# Rare classes get higher weights so the model doesn't ignore them.
weights = compute_class_weight(
    class_weight='balanced', 
    classes=unique_classes, 
    y=all_labels 
)
class_weights_dict = dict(enumerate(weights))
print(f"Calculated Class Weights: {class_weights_dict}")


# --- 5. MODEL DEFINITION ---
def make_model(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)
    
    # Normalizes pixel values from 0-255 to 0-1 for mathematical stability
    x = layers.Rescaling(1.0 / 255)(inputs)

    # Entry block: Uses standard Conv2D because RGB input has only 3 channels (computationally cheap)
    x = layers.Conv2D(32, 3, strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    previous_block_activation = x

    # Backbone: Loops to create deeper feature extractors (32 -> 64 -> 128 filters)
    for size in [32, 64, 128]:
        # Pre-Activation Pattern (ReLU -> Conv): Keeps the residual path clean for better gradient flow
        x = layers.Activation("relu")(x)
        
        # SeparableConv2D: Splits convolution into spatial/depthwise steps. 
        # Uses ~90% fewer parameters than standard Conv2D, saving VRAM.
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        
        # Strides=2 downsamples the image (e.g., 64x64 -> 32x32) to capture larger features
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
        
        # Project the residual connection to match the new size/filter count
        residual = layers.Conv2D(size, 1, strides=2, padding="same")(previous_block_activation)
        
        # Skip Connection: Adds original info back to the processed info to prevent vanishing gradients
        x = layers.add([x, residual])
        previous_block_activation = x
    
    # Exit blocks: High-level feature extraction
    x = layers.SeparableConv2D(512, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    
    # GlobalAveragePooling: Summarizes each feature map into a single number (avoids flattening)
    x = layers.GlobalAveragePooling2D()(x)

    # Dropout: Randomly disables 50% of neurons during training to prevent overfitting
    x = layers.Dropout(0.5)(x)
    
    # Softmax: Converts raw scores into probability percentages (sum = 1.0)
    outputs = layers.Dense(num_classes, activation="softmax")(x)
    return keras.Model(inputs, outputs)

model = make_model(input_shape=image_size + (3,), num_classes=num_classes)

# --- 6. COMPILE ---
model.compile(
    # Adam optimizer with a safe learning rate (Karpathy constant) for custom models
    optimizer=keras.optimizers.Adam(3e-4),
    
    # from_logits=False is REQUIRED because our final layer is Softmax (already probabilities)
    loss=keras.losses.CategoricalCrossentropy(from_logits=False), 
    metrics=["accuracy"],
)

# --- 7. TRAINING ---
history = model.fit(
    train_ds,
    epochs=epochs,
    validation_data=test_ds,
    verbose=1,
    class_weight=class_weights_dict # Applies the fairness penalties calculated earlier
)

# --- 8. EVALUATION & SAVING ---
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"Test Accuracy: {test_acc:.4f}")
model.save("histogramV3.keras")

# ==========================================
#      VISUALIZATION SECTION (ADDED)
# ==========================================

# 1. Plot Training History (Loss & Accuracy Curves)
def tr_plot(history, start_epoch=0):
    tacc = history.history['accuracy'][start_epoch:]
    vacc = history.history['val_accuracy'][start_epoch:]
    tloss = history.history['loss'][start_epoch:]
    vloss = history.history['val_loss'][start_epoch:]
    epochs = list(range(start_epoch + 1, start_epoch + len(tacc) + 1))

    plt.style.use('fivethirtyeight')
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    # Loss Plot: Look for divergence (Red down, Green up) which indicates overfitting
    axes[0].plot(epochs, tloss, 'r', label='Training Loss')
    axes[0].plot(epochs, vloss, 'g', label='Validation Loss')
    axes[0].set_title('Training vs Validation Loss')
    axes[0].legend()

    # Accuracy Plot
    axes[1].plot(epochs, tacc, 'r', label='Training Accuracy')
    axes[1].plot(epochs, vacc, 'g', label='Validation Accuracy')
    axes[1].set_title('Training vs Validation Accuracy')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

tr_plot(history)

# 2. Confusion Matrix & Analysis
def print_info(y_true, preds, classes):
    # Argmax converts probabilities (e.g. [0.1, 0.9, 0]) back to class integers (e.g. 1)
    y_pred_indices = np.argmax(preds, axis=1)
    
    # Generates the matrix of True vs Predicted counts
    cm = confusion_matrix(y_true, y_pred_indices)
    
    plt.figure(figsize=(10, 8))
    # Heatmap visualizes errors: Diagonal = Correct, Off-diagonal = Errors
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title('Confusion Matrix')
    plt.show()
    
    print("\nClassification Report:\n----------------------")
    print(classification_report(y_true, y_pred_indices, target_names=classes))

# PREPARE DATA FOR ANALYSIS
print("\n--- Generating Analysis Graphs ---")

# 1. Extract True Labels from the One-Hot dataset
y_true_integers = []
for images, labels in test_ds:
    # Iterate through batch and convert One-Hot vectors back to single integers
    y_true_integers.extend(np.argmax(labels.numpy(), axis=1))
y_true_integers = np.array(y_true_integers)

# 2. Get Predictions
preds = model.predict(test_ds)

# 3. Get Class Names from the raw wrapper (ensures correct order)
class_names = test_ds_raw.class_names 

# 4. Run Analysis
print_info(y_true_integers, preds, class_names)

