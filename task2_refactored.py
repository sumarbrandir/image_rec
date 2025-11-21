import numpy as np
import mnist

class MiniBatchNN:
    def __init__(self, input_size=784, hidden_size=200, output_size=10, seed=42):
        np.random.seed(seed)
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(1 / input_size)
        self.b1 = np.random.randn(hidden_size) * np.sqrt(1 / input_size)
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(1 / hidden_size)
        self.b2 = np.random.randn(output_size) * np.sqrt(1 / hidden_size)

    @staticmethod
    def sigmoid(z):
        return 1 / (1 + np.exp(-z))

    @staticmethod
    def softmax_batch(Z):
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward_batch(self, X_batch):
        H = self.sigmoid(X_batch @ self.W1 + self.b1)
        Z = H @ self.W2 + self.b2
        Y_prob = self.softmax_batch(Z)
        return Y_prob

    @staticmethod
    def cross_entropy_loss(Y_prob, Y_true):
        B = Y_true.shape[0]
        eps = 1e-12
        probs = Y_prob[np.arange(B), Y_true]
        loss = -np.mean(np.log(probs + eps))
        return loss

X_train = mnist.download_and_parse_mnist_file("/Users/lika/stuff/image_recognition/data/train-images-idx3-ubyte.gz")
Y_train = mnist.download_and_parse_mnist_file("/Users/lika/stuff/image_recognition/data/train-labels-idx1-ubyte.gz")
X_train_flat = X_train.reshape(X_train.shape[0], -1)

nn = MiniBatchNN()
B = 100
idx = np.random.choice(X_train_flat.shape[0], B, replace=False)
X_batch = X_train_flat[idx]
Y_batch = Y_train[idx]

Y_prob = nn.forward_batch(X_batch)
loss = nn.cross_entropy_loss(Y_prob, Y_batch)
print(loss)

