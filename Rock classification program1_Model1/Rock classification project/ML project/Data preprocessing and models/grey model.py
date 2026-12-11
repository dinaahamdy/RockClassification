import keras
from keras import layers
import tensorflow as tf
import numpy as np
from sklearn.utils import compute_class_weight


tf.keras.mixed_precision.set_global_policy('mixed_float16') 

image_size = (224, 224)
batch_size = 6 
num_classes = 4
 

# --- Data Loading (CRITICAL CHANGE 1: Set color_mode='grayscale') ---

# تحميل بيانات التدريب
train_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\grey data\train",
    image_size=image_size,
    batch_size=batch_size,
    color_mode='grayscale', # IMPORTANT: Loads as 1 channel
    shuffle=True # Ensure shuffling is on for training
)

# تحميل بيانات الاختبار
test_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\grey data\test",
    image_size=image_size,
    batch_size=batch_size,
    color_mode='grayscale', # IMPORTANT: Loads as 1 channel
    shuffle=False # Do not shuffle test data
)

# --- CRITICAL FIX: Convert labels to One-Hot Encoding for stable loss with mixed_float16 ---
# We use this robust method which is better for numerical stability with class weights.
def map_to_one_hot(image, label):
    return image, tf.one_hot(label, depth=num_classes) # [1,0,0,0] for class 1, etc.

train_ds = train_ds.map(map_to_one_hot)
test_ds = test_ds.map(map_to_one_hot)

# --- Class Weight Calculation (Must adjust to use one-hot labels) ---

print("\n--- Calculating Class Weights ---")
# Reload train_ds temporarily just to get sparse labels for weight calculation
temp_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\grey data\train",
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False # No need to shuffle here
)
train_labels = []
for _, labels in temp_ds:
    train_labels.append(labels.numpy())

all_labels = np.concatenate(train_labels)
unique_classes = np.unique(all_labels)
weights = compute_class_weight(
    class_weight='balanced', 
    classes=unique_classes, 
    y=all_labels 
)
class_weights_dict = dict(enumerate(weights))
print("Calculated Class Weights (index: weight). ")
print(class_weights_dict)


def make_model(input_shape, num_classes):
    # Input shape is (224, 224, 1) for grayscale
    inputs = keras.Input(shape=input_shape)  
    x = layers.Rescaling(1.0 / 255)(inputs)

    # Entry block
    x = layers.Conv2D(32, 3, strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    previous_block_activation = x

    for size in [32, 64, 128]:
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=1, padding="same")(x)
        residual = layers.Conv2D(size, 1, strides=1, padding="same")(previous_block_activation)
        x = layers.add([x, residual])
        previous_block_activation = x
    

    x = layers.SeparableConv2D(512, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)

    units = 1 if num_classes == 2 else num_classes
    x = layers.Dropout(0.25)(x)
    # Output layer still uses activation=None (logits)
    outputs = layers.Dense(units, activation=None)(x) 
    return keras.Model(inputs, outputs)


# Input shape is (224, 224, 1) for grayscale
model = make_model(input_shape=image_size + (1,), num_classes=num_classes)


# CRITICAL FIX: Switched to CategoricalCrossentropy (from Sparse)
# Because labels are one-hot, this is the correct loss, and it's numerically stable
# when combined with mixed precision and class weights.
model.compile(
    optimizer=keras.optimizers.Adam(3e-4), 
    loss=keras.losses.CategoricalCrossentropy(from_logits=True) if num_classes > 2 else keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

epochs = 20


# ---- تدريب النموذج و حفظ النتائج ----
history = model.fit(
    train_ds,
    epochs=epochs,
    verbose=1, 
    class_weight= class_weights_dict 
)


# ---- تقييم النموذج على بيانات الاختبار ----
test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"Evaluating model on test_ds data: ")
print(f"(Loss): {test_loss:.4f}")
print(f"(Accuracy): {test_acc:.4f}")

# ---- طباعة نتائج التدريب لكل Epoch ----
print("results while training:")
for i in range(epochs):
    epoch_loss = history.history['loss'][i]
    epoch_acc = history.history['accuracy'][i]
    print(f"Epoch {i+1}: Loss={epoch_loss:.4f}, Accuracy={epoch_acc:.4f}")

model.save("weighted_grayscale.keras")