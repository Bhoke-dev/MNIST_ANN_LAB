
import tensorflow as tf
import numpy as np

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

# Flatten images
x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

print("Training data:", x_train.shape)
print("Testing data:", x_test.shape)

# Build the Artificial Neural Network
model = tf.keras.Sequential([

    # Input layer
    tf.keras.layers.Input(shape=(784,)),

    # First hidden layer
    tf.keras.layers.Dense(128, activation='relu'),

    # Second hidden layer
    tf.keras.layers.Dense(64, activation='relu'),

    # Output layer
    tf.keras.layers.Dense(10, activation='softmax')

])

# Display the model architecture
model.summary()

# Compile the ANN model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\nANN model compiled successfully!")

# Train the ANN model
history = model.fit(
    x_train,
    y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.2
)

print("\nANN training completed!")
# Save the trained ANN model
model.save("models/mnist_ann.keras")

print("\nModel saved successfully!")
# Evaluate the ANN using testing data
test_loss, test_accuracy = model.evaluate(x_test, y_test)
print("\nANN MODEL EVALUATION")
print("Test Loss:", test_loss)
print("Test Accuracy:", test_accuracy * 100, "%")