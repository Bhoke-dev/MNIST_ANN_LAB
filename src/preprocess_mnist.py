
import tensorflow as tf
import numpy as np

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Display original pixel values
print("Before normalization:")
print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

# Normalize pixel values
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Display normalized pixel values
print("\nAfter normalization:")
print("Minimum pixel value:", x_train.min())
print("Maximum pixel value:", x_train.max())

# Display dataset shapes
print("\nTraining data shape:", x_train.shape)
print("Testing data shape:", x_test.shape)

# Flatten the images
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

# Display new shapes
print("\nAfter flattening:")
print("Training data shape:", x_train.shape)
print("Testing data shape:", x_test.shape)
