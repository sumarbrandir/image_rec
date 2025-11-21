import numpy as np
import mnist

X = mnist.download_and_parse_mnist_file( \
"/Users/lika/stuff/image_recognition/data/train-images-idx3-ubyte.gz")
Y = mnist.download_and_parse_mnist_file( \
"/Users/lika/stuff/image_recognition/data/train-labels-idx1-ubyte.gz")

X_test = np.array(X)
Y_test = np.array(Y)

# flatten each MNIST image from (28,28) to a 784-dimensional vector
X_test_flat = X_test.reshape(X_test.shape[0], -1)

d = 784 # size of input layer
M = 200 # size of hidden layer
C = 10 # size of output layer
np.random.seed(42) # use random seed such that output is fixed

# scale the weights so that the variance of each layer’s output is roughly 1
W1 = np.random.randn(d, M) * np.sqrt(1/d) # weights between input and hidden layer
b1 = np.random.randn(M) * np.sqrt(1/d) # biases for hidden layer
W2 = np.random.randn(M, C) * np.sqrt(1/M) # weights between hidden and output layer
b2 = np.random.randn(C) * np.sqrt(1/M) # biases for output layer

# the sigmoid function is used as the activation function for the hidden layer
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# uses normalization to get valid probabilities per sample
def softmax_batch(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

# takes in a batch of images (B, 784), returns probability distributions for all samples in batch (B, 10)
def forward_batch(X_batch, W1, b1, W2, b2):
    H = sigmoid(X_batch @ W1 + b1)
    Z = H @ W2 + b2
    Y_prob = softmax_batch(Z)
    return Y_prob

# takes in predicted probability distributions for a mini-batch of B samples, outputs true labels for the batch
def cross_entropy_loss(Y_prob, Y_true):
    B = Y_true.shape[0]
    eps = 1e-12 # to prevent log(0) errors
    probs = Y_prob[np.arange(B), Y_true] # selects the predicted probability for the correct class of each sample
    loss = -np.mean(np.log(probs + eps)) # calculate cross entropy loss
    return loss

B = 100 # batch size
idx = np.random.choice(X.shape[0], B, replace=False)
X_batch = X[idx].reshape(B, -1)
Y_batch = Y[idx]

Y_prob = forward_batch(X_batch, W1, b1, W2, b2)
loss = cross_entropy_loss(Y_prob, Y_batch)
print(loss) # output cross entropy error


