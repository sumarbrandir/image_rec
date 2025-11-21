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

# the softmax function is used as the activation function for the output layer
def softmax(z):
    exp_z = np.exp(z - np.max(z))
    return exp_z / np.sum(exp_z)

# the neural network function which takes a 784-dimensional vector as input, and outputs 0-9 
def f(x):
    h = sigmoid(x @ W1 + b1)
    y_prob = softmax(h @ W2 + b2)
    return np.argmax(y_prob)

i = int(input("Enter an integer 0-9999: "))
x_i = X_test_flat[i] # select the i-th image
y_pred = f(x_i)
print("Predicted digit:", y_pred)




