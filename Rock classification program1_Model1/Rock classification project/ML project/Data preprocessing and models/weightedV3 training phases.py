import keras
from keras import layers
from keras.callbacks import ReduceLROnPlateau, EarlyStopping
import tensorflow as tf
import numpy as np
from sklearn.utils import compute_class_weight
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os

# --- 1. CONFIGURATION ---
tf.keras.mixed_precision.set_global_policy('mixed_float16')
image_size = (224, 224)
batch_size = 32
num_classes = 4
ADDITIONAL_EPOCHS = 40  

# --- 2. DATA LOADING ---
train_dir = r"C:\ML project\cleaned data\train"
test_dir = r"C:\ML project\cleaned data\test"

train_ds = keras.utils.image_dataset_from_directory(
    train_dir, image_size=image_size, batch_size=batch_size, shuffle=True
)

test_ds_raw = keras.utils.image_dataset_from_directory(
    test_dir, image_size=image_size, batch_size=batch_size, shuffle=False
)

def map_to_one_hot(image, label):
    return image, tf.one_hot(label, depth=num_classes)

train_ds = train_ds.map(map_to_one_hot)
test_ds = test_ds_raw.map(map_to_one_hot)

# --- 3. CLASS WEIGHTS ---
print("\n--- Calculating Class Weights ---")
temp_ds = keras.utils.image_dataset_from_directory(
    train_dir, image_size=image_size, batch_size=batch_size, shuffle=False 
)
train_labels = []
for _, labels in temp_ds:
    train_labels.append(labels.numpy())

all_labels = np.concatenate(train_labels)
unique_classes = np.unique(all_labels)
weights = compute_class_weight(
    class_weight='balanced', classes=unique_classes, y=all_labels 
)
class_weights_dict = dict(enumerate(weights))
print(f"Weights: {class_weights_dict}")

# --- 4. LOAD SAVED MODEL ---
model_path = "weightedV3 normal.keras"
print(f"\nLoading model from: {model_path}...")
model = keras.models.load_model(model_path)

# --- 5. COMPILE & CALLBACKS ---
# Re-compile to ensure the optimizer is fresh and ready for fine-tuning
model.compile(
    optimizer=keras.optimizers.Adam(1e-4), # Lower LR for fine-tuning (Stability)
    loss=keras.losses.CategoricalCrossentropy(from_logits=False), 
    metrics=["accuracy"],
)

callbacks = [
    ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=1e-6, verbose=1),
    # Patience 8 means if it stops learning at epoch 5, it waits until epoch 13 to quit.
    EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, verbose=1)
]

# --- 6. CONTINUE TRAINING ---
print(f"\n--- Continuing Training for up to {ADDITIONAL_EPOCHS} epochs ---")
history = model.fit(
    train_ds,
    epochs=ADDITIONAL_EPOCHS, 
    validation_data=test_ds,
    verbose=1,
    class_weight=class_weights_dict,
    callbacks=callbacks
)

# --- 7. VISUALIZATION FUNCTIONS ---
def tr_plot(history, start_epoch=0):
    tacc = history.history['accuracy'][start_epoch:]
    vacc = history.history['val_accuracy'][start_epoch:]
    tloss = history.history['loss'][start_epoch:]
    vloss = history.history['val_loss'][start_epoch:]
    epochs = list(range(start_epoch + 1, start_epoch + len(tacc) + 1))
    
    if len(vloss) == 0:
        print("Not enough history to plot.")
        return

    best_loss_idx = np.argmin(vloss)
    best_acc_idx  = np.argmax(vacc)
    best_val_loss = vloss[best_loss_idx]
    best_val_acc  = vacc[best_acc_idx]

    plt.style.use('fivethirtyeight')
    fig, axes = plt.subplots(1, 2, figsize=(15, 8))

    # Loss Plot
    axes[0].plot(epochs, tloss, 'r', label='Training Loss')
    axes[0].plot(epochs, vloss, 'g', label='Validation Loss')
    axes[0].scatter(epochs[best_loss_idx], best_val_loss, s=150, c='blue',
                     label=f'Best Epoch (Loss) = {epochs[best_loss_idx]}')
    axes[0].set_title('Training vs Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].legend()

    # Accuracy Plot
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

def print_info(y_true, preds, classes, print_code, save_dir, subject):
    new_dict = {i: name for i, name in enumerate(classes)}
    os.makedirs(save_dir, exist_ok=True)
    
    errors = 0
    true_class, pred_class, prob_list, error_indices, y_pred_indices = [], [], [], [], []

    for i, p in enumerate(preds):
        pred_index = np.argmax(p)
        true_index = y_true[i]
        y_pred_indices.append(pred_index)

        if pred_index != true_index:
            true_class.append(new_dict[true_index])
            pred_class.append(new_dict[pred_index])
            prob_list.append(p[pred_index])
            error_indices.append(true_index)
            errors += 1

    if print_code != 0 and errors > 0:
        r = min(print_code, errors)
        header = f"{'Error #':^10s}{'Predicted':^20s}{'True':^20s}{'Prob':^10s}"
        print(header)
        print("-" * 60)
        for i in range(r):
            print(f"{i+1:^10d}{pred_class[i]:^20s}{true_class[i]:^20s}{prob_list[i]:^10.4f}")

    if errors > 0:
        plot_bar, plot_class_list = [], []
        for key, value in new_dict.items():
            count = error_indices.count(key)
            if count != 0:
                plot_bar.append(count)
                plot_class_list.append(value)
        
        sorted_lists = sorted(zip(plot_bar, plot_class_list), reverse=True)
        plot_bar, plot_class_list = zip(*sorted_lists)
        plt.figure(figsize=(10, len(plot_class_list) * 0.5 + 2))
        plt.barh(plot_class_list, plot_bar, color=sns.color_palette("rocket", len(plot_class_list)))
        plt.title("Errors by Class on Test Set")
        plt.show()

    y_pred_np = np.array(y_pred_indices)
    cm = confusion_matrix(y_true, y_pred_np)
    print("\nClassification Report:\n----------------------\n")
    print(classification_report(y_true, y_pred_np, target_names=classes))

    plt.figure(figsize=(8, 8))
    sns.heatmap(cm, annot=True, cmap='Blues', fmt='g', cbar=True,
                xticklabels=classes, yticklabels=classes)
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title("Confusion Matrix")
    plt.show()

# --- 8. EXECUTE VISUALIZATION ---
print("\n--- Generating Visualization ---")

tr_plot(history, 0)

# Prepare Data for Analysis (Corrected for One-Hot)
y_true = []
for _, labels in test_ds: 
    y_true.extend(np.argmax(labels.numpy(), axis=1))
y_true = np.array(y_true)

preds = model.predict(test_ds)
CLASS_NAMES = test_ds_raw.class_names

print_info(
    y_true=y_true,
    preds=preds,
    classes=CLASS_NAMES,
    print_code=5,
    save_dir="results_phase2",
    subject="Rock_Classification_Extended"
)

# Save Final Model
model.save("weightedV3normal_more_epochs.keras")
print("Saved final extended model.")