import keras
from keras import layers
import tensorflow as tf
import numpy as np
from sklearn.utils import compute_class_weight
from keras.callbacks import ReduceLROnPlateau, EarlyStopping
import matplotlib.pyplot as plt
import os
import seaborn as sns # <-- NEW IMPORT
from sklearn.metrics import confusion_matrix, classification_report # <-- NEW IMPORT

# --- VRAM OPTIMIZATION ---
tf.keras.mixed_precision.set_global_policy('mixed_float16') 

image_size = (224, 224)
batch_size = 6
num_classes = 4
MAX_EPOCHS = 50 
model_path = "custom_rock_classifier_optimized.keras"

# --- Data Loading (3-Channel RGB with Histogram Equalization) ---
# NOTE: We now explicitly save class_names from the loader
train_data_dir = r"C:\ML project\Histogram equalization data\train"
test_data_dir = r"C:\ML project\Histogram equalization data\test"

temp_ds = keras.utils.image_dataset_from_directory(
    train_data_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False 
)

train_ds = keras.utils.image_dataset_from_directory(
    train_data_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=True
)

val_ds = keras.utils.image_dataset_from_directory(
    test_data_dir,
    image_size=image_size,
    batch_size=batch_size,
    shuffle=False # Shuffle must be False for correct evaluation/plotting later
)

# Get the class names (labels) for plotting
CLASS_NAMES = val_ds.class_names
print(f"Detected Class Names: {CLASS_NAMES}")


# --- CRITICAL FIX: Convert labels to One-Hot Encoding ---
def map_to_one_hot(image, label):
    # This is necessary when using CategoricalCrossentropy loss
    return image, tf.one_hot(label, depth=num_classes)

train_ds = train_ds.map(map_to_one_hot)
val_ds_one_hot = val_ds.map(map_to_one_hot) # Use one-hot for training/evaluation


# --- Class Weight Calculation ---
print("\n--- Calculating Class Weights ---")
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


# --- Model Definition ---
def make_model(input_shape, num_classes):
    inputs = keras.Input(shape=input_shape)
    
    # Data Augmentation 
    x = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.1),
        layers.RandomZoom(0.1),
    ])(inputs)
    
    x = layers.Rescaling(1.0 / 255)(x)

    # Entry block
    x = layers.Conv2D(32, 3, strides=1, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    previous_block_activation = x

    # Xception-like blocks with Residual Connections
    for size in [64, 128, 256]: 
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.SeparableConv2D(size, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D(3, strides=2, padding="same")(x)
        
        # Residual connection
        residual = layers.Conv2D(size, 1, strides=2, padding="same")(previous_block_activation)
        x = layers.add([x, residual])
        previous_block_activation = x
    
    # Exit blocks
    x = layers.SeparableConv2D(512, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.GlobalAveragePooling2D()(x)

    # Classification Head
    x = layers.Dropout(0.2)(x) 
    # Must use dtype="float32" for the final output layer when using mixed_float16 policy
    outputs = layers.Dense(num_classes, activation=None, dtype="float32")(x) 
    return keras.Model(inputs, outputs)


model = make_model(input_shape=image_size + (3,), num_classes=num_classes)


# --- Callbacks for Aggressive Optimization ---
callbacks = [
    # Reduce LR if validation loss stalls for 3 epochs
    ReduceLROnPlateau(
        monitor='val_loss', 
        factor=0.2, 
        patience=3, 
        min_lr=1e-7, 
        verbose=1
    ),
    # Stop training if validation loss hasn't improved after 8 epochs
    EarlyStopping(
        monitor='val_loss', 
        patience=8, 
        restore_best_weights=True,
        verbose=1
    )
]

# --- Compile with Aggressive Initial LR ---
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3), 
    loss=keras.losses.CategoricalCrossentropy(from_logits=True), 
    metrics=["accuracy"],
)


# ---- Train the Model ----
print(f"\n--- Starting Training for up to {MAX_EPOCHS} Epochs ---")
history = model.fit(
    train_ds,
    epochs=MAX_EPOCHS,
    verbose=1, 
    class_weight=class_weights_dict,
    validation_data=val_ds_one_hot, 
    callbacks=callbacks 
)


# ---- Plotting Function (Training History) ----
def tr_plot(history, start_epoch=0):
    """
    Plots the training and validation loss and accuracy over epochs.
    """
    tacc = history.history['accuracy'][start_epoch:]
    vacc = history.history['val_accuracy'][start_epoch:]
    tloss = history.history['loss'][start_epoch:]
    vloss = history.history['val_loss'][start_epoch:]

    epochs = list(range(start_epoch + 1, start_epoch + len(tacc) + 1))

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
                     label=f'Best Epoch (Loss) = {epochs[best_loss_idx]}')
    axes[0].set_title('Training vs Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    # ---- Accuracy Plot ----
    axes[1].plot(epochs, tacc, 'r', label='Training Accuracy')
    axes[1].plot(epochs, vacc, 'g', label='Validation Accuracy')
    axes[1].scatter(epochs[best_acc_idx], best_val_acc, s=150, c='blue',
                     label=f'Best Epoch (Accuracy) = {epochs[best_acc_idx]}')
    axes[1].set_title('Training vs Validation Accuracy')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()

    plt.tight_layout()
    plt.show()

tr_plot(history, 0)


# ---- Model Analysis Function (Adapted for tf.data.Dataset) ----
def print_info(y_true, preds, classes, print_code, save_dir, subject):
    """
    Generates and plots the classification report, confusion matrix, 
    and error analysis for a classification model.
    
    NOTE: Adapted to use true labels (y_true) and predictions (preds) 
    directly, as tf.data.Dataset does not expose .filenames or .labels 
    like ImageDataGenerator does.
    """
    
    # ======== استخراج بيانات أساسية (Already provided as arguments) ========
    # classes: list of class names (e.g., ['basalt', 'granite', ...])
    # y_true: true labels (integer indices)
    # preds: model predictions (probabilities/logits)

    # ======== تحويل الـ dict (Create index-to-name map) ========
    new_dict = {i: name for i, name in enumerate(classes)}  # {0:'basalt', 1:'granite', ...}
    
    # ======== حفظ dict في ملف ========
    os.makedirs(save_dir, exist_ok=True)
    dict_name = f"{subject}-{len(classes)}.txt"
    dict_path = os.path.join(save_dir, dict_name)

    with open(dict_path, "w") as f:
        f.write(str(new_dict))

    # ======== تحليل الأخطاء ========
    errors = 0
    true_class = []
    pred_class = []
    prob_list = []
    error_indices = []
    y_pred_indices = []

    for i, p in enumerate(preds):
        pred_index  = np.argmax(p)
        true_index  = y_true[i]

        y_pred_indices.append(pred_index)

        if pred_index != true_index:  # misclassification
            # No file names, but we can log the misclassification details
            true_class.append( new_dict[true_index] )
            pred_class.append( new_dict[pred_index] )
            prob_list.append( p[pred_index] )
            error_indices.append(true_index)
            errors += 1

    # ======== طباعة الأخطاء لو print_code > 0 (Simplified error list) ========
    if print_code != 0:
        if errors > 0:
            r = min(print_code, errors)

            header = f"{'Error #':^10s}{'Predicted':^20s}{'True':^20s}{'Prob':^10s}"
            print(header)
            print("-" * 60)

            for i in range(r):
                line = f"{i+1:^10d}{pred_class[i]:^20s}{true_class[i]:^20s}{prob_list[i]:^10.4f}"
                print(line)

        else:
            print("Perfect Accuracy → No errors found.")

    # ======== رسم عدد الأخطاء في كل فئة ========
    if errors > 0:
        plot_bar   = []
        plot_class = []

        for key, value in new_dict.items():
            count = error_indices.count(key)
            if count != 0:
                plot_bar.append(count)
                plot_class.append(value)

        # Sort based on error count (highest first)
        sorted_lists = sorted(zip(plot_bar, plot_class), reverse=True)
        plot_bar, plot_class = zip(*sorted_lists)
        
        plt.figure(figsize=(10, len(plot_class) * 0.5 + 2))
        plt.barh(plot_class, plot_bar, color=sns.color_palette("rocket", len(plot_class)))
        plt.title("Errors by Class on Test Set (Classes with Mismatches)")
        plt.xlabel("Count")
        plt.show()

    # ======== Confusion Matrix + Classification Report ========
    if len(classes) <= 30: # Condition for plotting is maintained
        
        y_pred_np = np.array(y_pred_indices)

        cm = confusion_matrix(y_true, y_pred_np)
        clr = classification_report(y_true, y_pred_np, target_names=classes)

        length = len(classes)
        fig_w  = 8 if length < 8 else int(length * 0.6)
        fig_h  = 8 if length < 8 else int(length * 0.6)

        plt.figure(figsize=(fig_w, fig_h))
        # Use classes for labeling the axes
        sns.heatmap(cm, annot=True, cmap='Blues', fmt='g', cbar=True,
                    xticklabels=classes, yticklabels=classes) 

        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.title("Confusion Matrix")
        plt.tight_layout()
        plt.show()

        print("\nClassification Report:\n----------------------\n")
        print(clr)
        
        # 

# ---- Data Preparation for print_info ----

# 1. Extract true labels (y_true)
print("\n--- Preparing Data for Analysis ---")
y_true = np.concatenate([y.numpy() for x, y in val_ds], axis=0) 

# 2. Generate predictions (preds) (Logits/Probabilities)
preds = model.predict(val_ds_one_hot)

# 3. Call the analysis function
print_info(
    y_true=y_true,
    preds=preds,
    classes=CLASS_NAMES,
    print_code=5,  # Changed to 5 to print the top 5 errors
    save_dir="results",
    subject="Rock_Classification"
)


# ---- Final Evaluation and Saving ----
test_loss, test_acc = model.evaluate(val_ds_one_hot, verbose=1)
print(f"\nEvaluating model on test_ds data (Best Epoch): ")
print(f"(Loss): {test_loss:.4f}")
print(f"(Accuracy): {test_acc:.4f}")

model.save(model_path)
print(f"\nModel saved successfully to: {model_path}")

# ---- Print all epoch results ----
print("\nresults while training:")
num_epochs_trained = len(history.history['loss'])
for i in range(num_epochs_trained):
    epoch_loss = history.history['loss'][i]
    epoch_acc = history.history['accuracy'][i]
    val_loss = history.history.get('val_loss', [0])[i]
    val_acc = history.history.get('val_accuracy', [0])[i]
    print(f"Epoch {i+1}: Loss={epoch_loss:.4f}, Acc={epoch_acc:.4f}, Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")