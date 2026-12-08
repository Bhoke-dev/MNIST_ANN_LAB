
import tensorflow as tf
import numpy as np
from sklearn.metrics import classification_report

# Load MNIST test dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize and flatten test images
x_test = x_test.astype("float32") / 255.0
x_test = x_test.reshape(10000, 784)

# Load trained ANN model
model = tf.keras.models.load_model("models/mnist_ann.keras")

print("ANN model loaded successfully!")

# Generate predictions
predictions = model.predict(x_test)

# Convert probabilities to predicted digit labels
predicted_labels = np.argmax(predictions, axis=1)

# Generate classification report
report = classification_report(
    y_test,
    predicted_labels,
    digits=4
)

print("\nANN CLASSIFICATION REPORT")
print("=========================")
print(report)

# Save report to a text file
with open("models/classification_report.txt", "w") as file:
    file.write(report)

print("\nClassification report saved successfully!")
