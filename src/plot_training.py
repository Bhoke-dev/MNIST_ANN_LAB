
import matplotlib.pyplot as plt
import tensorflow as tf

# Load MNIST dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize and flatten images
x_train = x_train.astype("float32") / 255.0
x_test = x_test.astype("float32") / 255.0

x_train = x_train.reshape(60000, 784)
x_test = x_test.reshape(10000, 784)

# Rebuild the model architecture
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(784,)),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax")
])

# Compile and load the saved model weights
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

model = tf.keras.models.load_model("models/mnist_ann.keras")

print("Saved ANN model loaded successfully!")

import numpy as np

# Make predictions using the saved model
predictions = model.predict(x_test)

# Convert predictions into digit labels
predicted_labels = np.argmax(predictions, axis=1)

# Display the first 10 predictions
plt.figure(figsize=(12, 5))

for i in range(10):
    plt.subplot(2, 5, i + 1)
    plt.imshow(x_test[i].reshape(28, 28), cmap="gray")
    plt.title(f"Predicted: {predicted_labels[i]}\nActual: {y_test[i]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("images/test_predictions.png")
plt.show()

print("Prediction visualization completed!")
