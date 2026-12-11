import numpy as np
import keras
from keras import layers

model_path = "my_trained_model.keras" # Ensure this path is correct
model = keras.models.load_model(model_path)

image_size = (224, 224)
batch_size =6
train_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\Histogram equalization data\train",
    image_size=image_size,
    batch_size=batch_size
)
test_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\Histogram equalization data\test",
    image_size=image_size,
    batch_size=batch_size,
)
epochs = 1  

history = model.fit(
    train_ds,
    epochs=epochs, 
    verbose=1 
)

model.save(model_path)

print("results while training:")
for i in range(epochs):
    epoch_loss = history.history['loss'][i]
    epoch_acc = history.history['accuracy'][i]
    print(f"Epoch {i+1}: Loss={epoch_loss:.4f}, Accuracy={epoch_acc:.4f}")

test_loss, test_acc = model.evaluate(test_ds, verbose=1)
print(f"Evaluating model on test_ds data: ")
print(f"(Loss): {test_loss:.4f}")
print(f"(Accuracy): {test_acc:.4f}")