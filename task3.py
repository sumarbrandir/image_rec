import numpy as np
import mnist

# load train and test data
X_train = mnist.download_and_parse_mnist_file( \
    "/Users/lika/stuff/image_recognition/data/train-images-idx3-ubyte.gz")
Y_train = mnist.download_and_parse_mnist_file( \
    "/Users/lika/stuff/image_recognition/data/train-labels-idx1-ubyte.gz")
X_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-images-idx3-ubyte.gz")
Y_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-labels-idx1-ubyte.gz")

# flatten each MNIST image from (28,28) to a 784-dimensional vector
X_train = np.array(X_train).reshape(-1, 784)
X_test = np.array(X_test).reshape(-1, 784)
Y_train = np.array(Y_train)
Y_test = np.array(Y_test)

d = 784 # size of input layer
M = 200 # size of hidden layer
C = 10 # size of output layer
B = 100 # mini-batch size
eta = 0.01 # learning rate
epochs = 5 # number of times the entire training data is used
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

# forward pass, returns activations of the hidden layer (B,M) and the predicted class probabilities from the softmax output (B,C)
def forward_batch(X_batch, W1, b1, W2, b2):
    H = sigmoid(X_batch @ W1 + b1)
    Z = H @ W2 + b2
    Y_prob = softmax_batch(Z)
    return H, Y_prob

# calculates average entropy loss
def cross_entropy_loss(Y_prob, Y_true):
    B = Y_true.shape[0]
    eps = 1e-12
    probs = Y_prob[np.arange(B), Y_true]
    return -np.mean(np.log(probs + eps))

# compares with true labels to compute fraction of correct predictions
def accuracy(Y_prob, Y_true):
    preds = np.argmax(Y_prob, axis=1) # selects the predicted class
    return np.mean(preds == Y_true)

# converts integer labels Y to one-hot vectors
def one_hot(Y, C):
    return np.eye(C)[Y]

N = X_train.shape[0]

for epoch in range(epochs):
    # shuffle training data at the start of each epoch
    idx_perm = np.random.permutation(N)
    X_train_shuffled = X_train[idx_perm]
    Y_train_shuffled = Y_train[idx_perm]
    epoch_loss = 0 # accumulate cross-entropy loss over the epoch

    for i in range(0, N, B):
        X_batch = X_train_shuffled[i:i+B] # slice into mini-batch of size B
        Y_batch = Y_train_shuffled[i:i+B]
        H, Y_prob = forward_batch(X_batch, W1, b1, W2, b2)
        Y_one_hot = one_hot(Y_batch, C) # convert true labels to one-hot vector

	# compute gradients through back propagation
        delta2 = (Y_prob - Y_one_hot) / B #error signal at output layer
        dW2 = H.T @ delta2
        db2 = np.sum(delta2, axis=0)
        delta1 = (delta2 @ W2.T) * H * (1-H) # error signal at hidden layer
        dW1 = X_batch.T @ delta1
        db1 = np.sum(delta1, axis=0)

	# update parameters with learning rate
        W2 -= eta * dW2
        b2 -= eta * db2
        W1 -= eta * dW1
        b1 -= eta * db1

	# accumulate loss, calculate value of loss function
        epoch_loss += cross_entropy_loss(Y_prob, Y_batch) * X_batch.shape[0]
    epoch_loss /= N

    # compute and log training & test accuracy per epoch
    _, Y_train_prob = forward_batch(X_train, W1, b1, W2, b2)
    _, Y_test_prob = forward_batch(X_test, W1, b1, W2, b2)
    train_acc = accuracy(Y_train_prob, Y_train)
    test_acc = accuracy(Y_test_prob, Y_test)
    print(epoch+1, epoch_loss, train_acc, test_acc)

# save parameters to a file
np.savez("mnist_params_3.npz", W1=W1, b1=b1, W2=W2, b2=b2)
data = np.load("mnist_params_3.npz")
W1, b1, W2, b2 = data['W1'], data['b1'], data['W2'], data['b2']



