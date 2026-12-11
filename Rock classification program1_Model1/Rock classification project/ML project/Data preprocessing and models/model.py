import keras
from keras import layers
import tensorflow as tf


tf.keras.mixed_precision.set_global_policy('mixed_float16')

image_size = (224, 224)
batch_size =8

# تحميل بيانات التدريب
train_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\RAW equal data\train",
    image_size=image_size,
    batch_size=batch_size
)




# تحميل بيانات الاختبار
test_ds = keras.utils.image_dataset_from_directory(
    r"C:\ML project\RAW equal data\test",
    image_size=image_size,
    batch_size=batch_size,
)


def make_model(input_shape, num_classes):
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
    

    x = layers.SeparableConv2D(256, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.MaxPooling2D(3, strides=1, padding="same")(x)

    units = 1 if num_classes == 2 else num_classes
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(units, activation=None)(x)
    return keras.Model(inputs, outputs)

num_classes = 4
model = make_model(input_shape=image_size + (3,), num_classes=num_classes)

model.compile(
    optimizer=keras.optimizers.Adam(3e-4),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True) if num_classes > 2 else keras.losses.BinaryCrossentropy(from_logits=True),
    metrics=["accuracy"],
)

epochs = 21


# ---- تدريب النموذج و حفظ النتائج ----
history = model.fit(
    train_ds,
    epochs=epochs,
    verbose=1  # يعرض تفاصيل التدريب في كل خطوة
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

# model.save("my_trained_model2.keras")
