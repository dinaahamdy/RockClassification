import os
import numpy as np
import keras
from keras import layers
import tensorflow as tf
import matplotlib.pyplot as plt

#  Image_Preprocessing --------------------------------------------------------------

IMG_SIZE = (224 , 224)
BATCH_SIZE = 32
TRAIN_DIRECTION = "C:\\ML project\\Rock data\\train"
VALIDATION_DIRECTION = "C:\\ML project\\Rock data\\val"
TEST_DIRECTION = "C:\\ML project\\Rock data\\test"


train_dataset = keras.utils.image_dataset_from_directory(
    TRAIN_DIRECTION,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

validation_dataset = keras.utils.image_dataset_from_directory(
    VALIDATION_DIRECTION,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)

test_dataset = keras.utils.image_dataset_from_directory(
    TEST_DIRECTION,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE
)
print("done")






