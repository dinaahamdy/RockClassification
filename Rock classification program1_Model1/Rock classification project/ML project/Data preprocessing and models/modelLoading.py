import keras
import numpy as np
from keras.utils import load_img, img_to_array
import tensorflow as tf

# Define the file path where you saved the model
# NOTE: If your file is in a different directory, use the full path here.
model_path = "C:\ML project\my_trained_model2.keras"

# Load the entire model
loaded_model = keras.models.load_model(model_path)

print("Model loaded successfully!")



# Define the image size used during training
image_size = (224, 224) 
batch_size =8

# test dataset for evaluation
test_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\Histogram equalization data\test",
    image_size=image_size,
    batch_size=batch_size,
)

# Load a new image for testing
# NOTE: Replace 'path/to/new_image.jpg' with the actual path
img = load_img("C:\ML project\cleaned data\\test\igneous rocks\\andesite rock 10.jpg", target_size=image_size) 
img_array = img_to_array(img)


# 1. Expand dimensions to create a batch of 1 image
# Shape goes from (224, 224, 3) to (1, 224, 224, 3)
img_array = np.expand_dims(img_array, axis=0) 

# 2. Normalize the image (Rescaling by 1.0 / 255)
img_array = img_array / 255.0

# Make the prediction (outputs are raw logits)
predictions_logits = loaded_model.predict(img_array)

# does the softmax function to make logits into probabilites
exp_logits = np.exp(predictions_logits - np.max(predictions_logits, axis=1, keepdims=True))
probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)


# Find the predicted class index (0, 1, 2, or 3)
predicted_class_index = np.argmax(probabilities, axis=1)[0]
confidence = np.max(probabilities) * 100

Class_names = ['igneous rocks', 'metamorphic rocks', 'minerals', 'sedimentary rocks']

print(f"\n--- Prediction Results ---")
print(f"Predicted Class : {Class_names[predicted_class_index]}")
print(f"Confidence: {confidence:.2f}%")

print("\n /////////////////////////////////////////////////////////////////////////////")
print(f"Evaluating model on test_ds data: ")
test_loss, test_acc = loaded_model.evaluate(test_ds, verbose=1)

print(f"(Loss): {test_loss:.4f}")
print(f"(Accuracy): {test_acc:.4f}")