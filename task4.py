import numpy as np
import mnist

activation = "relu"  # or "sigmoid"
train_mode = True

# load the mnist dataset, both images and labels for training and testing
X_train = mnist.download_and_parse_mnist_file( \
    "/Users/lika/stuff/image_recognition/data/train-images-idx3-ubyte.gz")
Y_train = mnist.download_and_parse_mnist_file( \
    "/Users/lika/stuff/image_recognition/data/train-labels-idx1-ubyte.gz")
X_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-images-idx3-ubyte.gz")
Y_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-labels-idx1-ubyte.gz")

# flatten each mnist image (28x28) into a 784-dimensional vector
X_train = np.array(X_train).reshape(-1, 784)
X_test = np.array(X_test).reshape(-1, 784)
Y_train = np.array(Y_train)
Y_test = np.array(Y_test)

# set hyperparameters for network and optimization
d = 784 # input layer size
M = 200 # hidden layer size
C = 10  # output layer size
B = 100 # mini-batch size
eta = 0.001 # learning rate
eps = 1e-8  # small value to prevent division by zero in rmsprop
rms_rho = 0.9 # decay rate used in rmsprop
dropout_rho = 0.2 # probability of dropping nodes
epochs = 10 # number of training epochs
np.random.seed(42) # set seed for reproducibility

# initialize weights and biases with variance scaling
W1 = np.random.randn(d, M) * np.sqrt(1/d)
b1 = np.random.randn(M) * np.sqrt(1/d)
W2 = np.random.randn(M, C) * np.sqrt(1/M)
b2 = np.random.randn(C) * np.sqrt(1/M)

# sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# relu activation function
def relu(z):
    return np.maximum(0, z)

# derivative of relu used for backpropagation
def relu_grad(z):
    return (z > 0).astype(float)

# softmax function for output layer
def softmax_batch(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

# forward propagation with support for both sigmoid and relu activations
# dropout is applied only when train_mode is true
def forward_batch(X_batch, W1, b1, W2, b2, activation="relu", dropout_rho=0.2, train_mode=True):
    Z1 = X_batch @ W1 + b1
    if activation == "sigmoid":
        H = sigmoid(Z1)
    elif activation == "relu":
        H = relu(Z1)

    # apply dropout to hidden layer (ignore some nodes randomly during training)
    H, mask = dropout(H, dropout_rho, train_mode)

    # compute output layer logits and apply softmax
    Z2 = H @ W2 + b2
    Y_prob = softmax_batch(Z2)
    return Z1, H, Y_prob, mask

# cross entropy loss function for classification
def cross_entropy_loss(Y_prob, Y_true):
    B = Y_true.shape[0]
    eps = 1e-12
    probs = Y_prob[np.arange(B), Y_true]
    return -np.mean(np.log(probs + eps))

# compute classification accuracy
def accuracy(Y_prob, Y_true):
    preds = np.argmax(Y_prob, axis=1)
    return np.mean(preds == Y_true)

# convert integer labels to one-hot encoded vectors
def one_hot(Y, C):
    return np.eye(C)[Y]

# dropout implementation: random masking during training, scaled output during testing
def dropout(H, rho, train_mode=True):
    if train_mode:
        mask = (np.random.rand(*H.shape) > rho).astype(float)
        H_dropout = H * mask
        return H_dropout, mask
    else:
        return H * (1 - rho), None

N = X_train.shape[0]

# initialize accumulators for rmsprop by storing moving average of squared gradients
h_W1 = np.zeros_like(W1)
h_b1 = np.zeros_like(b1)
h_W2 = np.zeros_like(W2)
h_b2 = np.zeros_like(b2)

for epoch in range(epochs):
    # shuffle training data for each epoch to improve generalization
    idx_perm = np.random.permutation(N)
    X_train_shuffled = X_train[idx_perm]
    Y_train_shuffled = Y_train[idx_perm]
    epoch_loss = 0

    for i in range(0, N, B):
        # create mini-batch
        X_batch = X_train_shuffled[i:i+B]
        Y_batch = Y_train_shuffled[i:i+B]

        # forward pass through network
        Z1, H, Y_prob, mask = forward_batch(X_batch, W1, b1, W2, b2, activation, dropout_rho, train_mode)
        Y_one_hot = one_hot(Y_batch, C)

        # compute output layer error
        delta2 = (Y_prob - Y_one_hot) / B
        dW2 = H.T @ delta2
        db2 = np.sum(delta2, axis=0)

        # compute hidden layer error using chosen activation function
        if activation == "sigmoid":
            delta1 = (delta2 @ W2.T) * H * (1-H)
        elif activation == "relu":
            delta1 = (delta2 @ W2.T) * relu_grad(Z1)
        if train_mode:
            delta1 *= mask  # apply dropout mask to gradient

        dW1 = X_batch.T @ delta1
        db1 = np.sum(delta1, axis=0)

        # update parameters using rmsprop optimization
        h_W1 = rms_rho * h_W1 + (1 - rms_rho) * (dW1**2)
        h_b1 = rms_rho * h_b1 + (1 - rms_rho) * (db1**2)
        h_W2 = rms_rho * h_W2 + (1 - rms_rho) * (dW2**2)
        h_b2 = rms_rho * h_b2 + (1 - rms_rho) * (db2**2)

        # adaptive learning rate update rule for rmsprop
        W1 -= eta / np.sqrt(h_W1 + eps) * dW1
        b1 -= eta / np.sqrt(h_b1 + eps) * db1
        W2 -= eta / np.sqrt(h_W2 + eps) * dW2
        b2 -= eta / np.sqrt(h_b2 + eps) * db2

        # accumulate loss for current mini-batch
        epoch_loss += cross_entropy_loss(Y_prob, Y_batch) * X_batch.shape[0]
    epoch_loss /= N

    # evaluate training and test accuracy after each epoch
    _, _, Y_train_prob, _ = forward_batch(X_train, W1, b1, W2, b2, activation, dropout_rho, train_mode=False)
    _, _, Y_test_prob, _ = forward_batch(X_test, W1, b1, W2, b2, activation, dropout_rho, train_mode=False)
    train_acc = accuracy(Y_train_prob, Y_train)
    test_acc = accuracy(Y_test_prob, Y_test)
    print(epoch+1, epoch_loss, train_acc, test_acc)

# save trained parameters for later reuse
np.savez("mnist_params_4.npz", W1=W1, b1=b1, W2=W2, b2=b2)

# load parameters from file
data = np.load("mnist_params_4.npz")
W1, b1, W2, b2 = data['W1'], data['b1'], data['W2'], data['b2']

