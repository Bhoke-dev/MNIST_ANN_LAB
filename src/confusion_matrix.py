
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# Load MNIST test dataset
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()

# Normalize and flatten test images
x_test = x_test.astype("float32") / 255.0
x_test = x_test.reshape(10000, 784)

# Load the trained ANN model
model = tf.keras.models.load_model("models/mnist_ann.keras")

print("ANN model loaded successfully!")

# Make predictions
predictions = model.predict(x_test)

# Convert probabilities into predicted digit labels
predicted_labels = np.argmax(predictions, axis=1)

# Generate confusion matrix
cm = confusion_matrix(y_test, predicted_labels)

# Display confusion matrix
display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

fig, ax = plt.subplots(figsize=(10, 10))
display.plot(cmap="Blues", ax=ax, values_format="d")

plt.title("MNIST ANN Confusion Matrix")
plt.savefig("images/confusion_matrix.png")
plt.show()

print("\nConfusion matrix generated successfully!")
