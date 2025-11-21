import numpy as np
import mnist

# -----------------------------
# Model
# -----------------------------
class SimpleNN:
    def __init__(self, input_dim=784, hidden_dim=200, output_dim=10, seed=42):
        np.random.seed(seed)
        self.d, self.M, self.C = input_dim, hidden_dim, output_dim
        self.W1 = np.random.randn(self.d, self.M) * np.sqrt(1/self.d)
        self.b1 = np.random.randn(self.M) * np.sqrt(1/self.d)
        self.W2 = np.random.randn(self.M, self.C) * np.sqrt(1/self.M)
        self.b2 = np.random.randn(self.C) * np.sqrt(1/self.M)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def softmax_batch(self, Z):
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

    def forward_batch(self, X):
        H = self.sigmoid(X @ self.W1 + self.b1)
        Z = H @ self.W2 + self.b2
        Y_prob = self.softmax_batch(Z)
        return H, Y_prob

    def one_hot(self, Y):
        return np.eye(self.C)[Y]

    def predict(self, X):
        _, Y_prob = self.forward_batch(X)
        return np.argmax(Y_prob, axis=1)


# -----------------------------
# Trainer
# -----------------------------
class Trainer:
    def __init__(self, model, X_train, Y_train, X_test, Y_test, batch_size=100, lr=0.01, epochs=5):
        self.model = model
        self.X_train = X_train
        self.Y_train = Y_train
        self.X_test = X_test
        self.Y_test = Y_test
        self.B = batch_size
        self.eta = lr
        self.epochs = epochs
        self.N = X_train.shape[0]

    def cross_entropy_loss(self, Y_prob, Y_true):
        B = Y_true.shape[0]
        eps = 1e-12
        probs = Y_prob[np.arange(B), Y_true]
        return -np.mean(np.log(probs + eps))

    def accuracy(self, Y_prob, Y_true):
        preds = np.argmax(Y_prob, axis=1)
        return np.mean(preds == Y_true)

    def train(self):
        for epoch in range(self.epochs):
            idx_perm = np.random.permutation(self.N)
            X_shuffled = self.X_train[idx_perm]
            Y_shuffled = self.Y_train[idx_perm]
            epoch_loss = 0

            for i in range(0, self.N, self.B):
                X_batch = X_shuffled[i:i+self.B]
                Y_batch = Y_shuffled[i:i+self.B]

                H, Y_prob = self.model.forward_batch(X_batch)
                Y_one_hot = self.model.one_hot(Y_batch)

# Backpropagation
                delta2 = (Y_prob - Y_one_hot) / X_batch.shape[0]
                dW2 = H.T @ delta2
                db2 = np.sum(delta2, axis=0)

                delta1 = (delta2 @ self.model.W2.T) * H * (1-H)
                dW1 = X_batch.T @ delta1
                db1 = np.sum(delta1, axis=0)

# Update parameters
                self.model.W2 -= self.eta * dW2
                self.model.b2 -= self.eta * db2
                self.model.W1 -= self.eta * dW1
                self.model.b1 -= self.eta * db1

                epoch_loss += self.cross_entropy_loss(Y_prob, Y_batch) * X_batch.shape[0]

            epoch_loss /= self.N

# Evaluate
            _, Y_train_prob = self.model.forward_batch(self.X_train)
            _, Y_test_prob = self.model.forward_batch(self.X_test)
            train_acc = self.accuracy(Y_train_prob, self.Y_train)
            test_acc = self.accuracy(Y_test_prob, self.Y_test)

            print(f"Epoch {epoch+1}: loss={epoch_loss:.4f}, train_acc={train_acc*100:.2f}%, test_acc={test_acc*100:.2f}%")

    def save_params(self, path="mnist_params.npz"):
        np.savez(path, W1=self.model.W1, b1=self.model.b1, W2=self.model.W2, b2=self.model.b2)

    def load_params(self, path="mnist_params.npz"):
        data = np.load(path)
        self.model.W1 = data['W1']
        self.model.b1 = data['b1']
        self.model.W2 = data['W2']
        self.model.b2 = data['b2']


# -----------------------------
# Load MNIST data
# -----------------------------
X_train = mnist.download_and_parse_mnist_file(
        "/Users/lika/stuff/image_recognition/data/train-images-idx3-ubyte.gz")
Y_train = mnist.download_and_parse_mnist_file(
        "/Users/lika/stuff/image_recognition/data/train-labels-idx1-ubyte.gz")
X_test = mnist.download_and_parse_mnist_file(
        "/Users/lika/stuff/image_recognition/data/t10k-images-idx3-ubyte.gz")
Y_test = mnist.download_and_parse_mnist_file(
        "/Users/lika/stuff/image_recognition/data/t10k-labels-idx1-ubyte.gz")

# Flatten images
X_train = np.array(X_train).reshape(-1, 784)
X_test = np.array(X_test).reshape(-1, 784)
Y_train = np.array(Y_train)
Y_test = np.array(Y_test)

# -----------------------------
# Run training
# -----------------------------
model = SimpleNN()
trainer = Trainer(model, X_train, Y_train, X_test, Y_test, batch_size=100, lr=0.01, epochs=5)
trainer.train()
trainer.save_params("mnist_params_3.npz")

