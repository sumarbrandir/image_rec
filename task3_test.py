import numpy as np
import mnist

# Load trained params
data = np.load("mnist_params_3.npz")
W1, b1, W2, b2 = data['W1'], data['b1'], data['W2'], data['b2']

# Load test data
X_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-images-idx3-ubyte.gz")
Y_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-labels-idx1-ubyte.gz")

X_test = np.array(X_test).reshape(-1, 784)
Y_test = np.array(Y_test)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def softmax_batch(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

def forward_batch(X_batch, W1, b1, W2, b2):
    H = sigmoid(X_batch @ W1 + b1)
    Z = H @ W2 + b2
    Y_prob = softmax_batch(Z)
    return Y_prob

def accuracy(Y_prob, Y_true):
    preds = np.argmax(Y_prob, axis=1)
    return np.mean(preds == Y_true)

# Run on test set
Y_prob_test = forward_batch(X_test, W1, b1, W2, b2)
test_acc = accuracy(Y_prob_test, Y_test)
print("Test accuracy:", test_acc)

