import numpy as np
import pickle
import mnist  # make sure you have a mnist loader

# load mnist data
X_train = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/train-images-idx3-ubyte.gz")
Y_train = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/train-labels-idx1-ubyte.gz")
X_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-images-idx3-ubyte.gz")
Y_test = mnist.download_and_parse_mnist_file(
    "/Users/lika/stuff/image_recognition/data/t10k-labels-idx1-ubyte.gz")

X_train = np.array(X_train).reshape(-1, 1, 28, 28) / 255.0
X_test = np.array(X_test).reshape(-1, 1, 28, 28) / 255.0
Y_train = np.array(Y_train)
Y_test = np.array(Y_test)

class SimpleCNN:
    def __init__(self, in_channels=1, num_filters=16, filter_size=3,
                 pool_d=2, pool_stride=2, M=200, C=10, dropout_rho=0.5,
                 eta=0.005, rms_rho=0.9, eps=1e-8, seed=42):
        np.random.seed(seed)
        self.in_channels = in_channels
        self.num_filters = num_filters
        self.filter_size = filter_size
        self.pool_d = pool_d
        self.pool_stride = pool_stride
        self.M = M
        self.C = C
        self.dropout_rho = dropout_rho
        self.eta = eta
        self.rms_rho = rms_rho
        self.eps = eps

        # conv parameters
        self.F = np.random.randn(num_filters, in_channels, filter_size, filter_size) * \
                 np.sqrt(2.0 / (in_channels * filter_size * filter_size))
        self.b_conv = np.zeros(num_filters)

        pooled_size = 28 // pool_stride

        # fully connected parameters
        self.W1 = np.random.randn(num_filters * pooled_size * pooled_size, M) * \
                  np.sqrt(2.0 / (num_filters * pooled_size * pooled_size))
        self.b1 = np.zeros(M)
        self.W2 = np.random.randn(M, C) * np.sqrt(2.0 / M)
        self.b2 = np.zeros(C)

        # rmsprop histories
        self.h_W1 = np.zeros_like(self.W1)
        self.h_b1 = np.zeros_like(self.b1)
        self.h_W2 = np.zeros_like(self.W2)
        self.h_b2 = np.zeros_like(self.b2)
        self.h_F = np.zeros_like(self.F)
        self.h_b_conv = np.zeros_like(self.b_conv)

    @staticmethod
    def relu(z): return np.maximum(0, z)
    @staticmethod
    def relu_grad(z): return (z > 0).astype(float)
    @staticmethod
    def softmax_batch(Z):
        exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
        return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)
    @staticmethod
    def cross_entropy_loss(Y_prob, Y_true):
        return -np.mean(np.log(Y_prob[np.arange(len(Y_true)), Y_true] + 1e-12))
    @staticmethod
    def accuracy(Y_prob, Y_true):
        return np.mean(np.argmax(Y_prob, axis=1) == Y_true)
    @staticmethod
    def one_hot(Y, C):
        return np.eye(C)[Y]

    def dropout(self, H, train_mode=True):
        if train_mode:
            mask = (np.random.rand(*H.shape) > self.dropout_rho) / (1.0 - self.dropout_rho)
            return H * mask, mask
        return H, None

    def conv_forward_batch(self, X, stride=1):
        B, C, H, W = X.shape
        K, _, R, _ = self.F.shape
        pad = R // 2
        H_out = (H + 2*pad - R) // stride + 1
        W_out = (W + 2*pad - R) // stride + 1
        X_padded = np.pad(X, ((0,0),(0,0),(pad,pad),(pad,pad)), 'constant')
        shape = (C, R, R, B, H_out, W_out)
        strides = (*X_padded.strides[1:], X_padded.strides[0], stride*X_padded.strides[2], stride*X_padded.strides[3])
        X_col = np.lib.stride_tricks.as_strided(X_padded, shape=shape, strides=strides).reshape(C*R*R, B*H_out*W_out)
        out_col = self.F.reshape(K, -1) @ X_col + self.b_conv[:, None]
        out = out_col.reshape(K, B, H_out, W_out).transpose(1, 0, 2, 3)
        return out, (X, self.F, self.b_conv, X_col, stride, pad)

    def conv_backward_batch(self, dout, cache):
        X, F, b_conv, X_col, stride, pad = cache
        B, C, H, W = X.shape
        K, _, R, _ = F.shape
        dout_col = dout.transpose(1, 0, 2, 3).reshape(K, -1)
        dF = (dout_col @ X_col.T).reshape(F.shape)
        db_conv = np.sum(dout_col, axis=1)
        dX_col = F.reshape(K, -1).T @ dout_col
        dX = np.zeros((B, C, H+2*pad, W+2*pad), dtype=dX_col.dtype)
        H_out = (H + 2*pad - R) // stride + 1
        W_out = (W + 2*pad - R) // stride + 1
        col_idx = 0
        for b in range(B):
            for i_out in range(H_out):
                for j_out in range(W_out):
                    patch = dX_col[:, col_idx].reshape(C, R, R)
                    h_start = i_out * stride
                    w_start = j_out * stride
                    dX[b, :, h_start:h_start+R, w_start:w_start+R] += patch
                    col_idx += 1
        if pad > 0:
            dX = dX[:, :, pad:-pad, pad:-pad]
        return dX, dF, db_conv

    @staticmethod
    def pool_forward(x, pool_d, stride):
        b, k, h, w = x.shape
        x_reshaped = x.reshape(b, k, h//pool_d, pool_d, w//pool_d, pool_d)
        y = x_reshaped.max(axis=(3,5))
        return y, (x, pool_d, stride)

    @staticmethod
    def pool_backward(dout, cache):
        x, pool_d, stride = cache
        y_fwd, _ = SimpleCNN.pool_forward(x, pool_d, stride)
        y_upsampled = y_fwd.repeat(pool_d, axis=2).repeat(pool_d, axis=3)
        mask = (x == y_upsampled)
        dout_upsampled = dout.repeat(pool_d, axis=2).repeat(pool_d, axis=3)
        return dout_upsampled * mask

    def forward_batch(self, X_batch, train_mode=True):
        conv_out, conv_cache = self.conv_forward_batch(X_batch)
        H_conv = self.relu(conv_out)
        pool_out, pool_cache = self.pool_forward(H_conv, self.pool_d, self.pool_stride)
        X_fc = pool_out.reshape(X_batch.shape[0], -1)
        H1 = X_fc @ self.W1 + self.b1
        H1_dropout, mask = self.dropout(H1, train_mode)
        Z2 = H1_dropout @ self.W2 + self.b2
        Y_prob = self.softmax_batch(Z2)
        return H1_dropout, Y_prob, mask, X_fc, conv_out, conv_cache, pool_cache

    def update_params(self, grads):
        for param, grad, h in zip([self.W1, self.b1, self.W2, self.b2, self.F, self.b_conv],
                                  grads,
                                  [self.h_W1, self.h_b1, self.h_W2, self.h_b2, self.h_F, self.h_b_conv]):
            h[:] = self.rms_rho*h + (1-self.rms_rho)*(grad**2)
            param -= self.eta / np.sqrt(h + self.eps) * grad

    def train(self, X_train, Y_train, X_test, Y_test, batch_size=100, epochs=30, train_mode=True):
        N = X_train.shape[0]
        pooled_size = 28 // self.pool_stride
        for epoch in range(epochs):
            idx_perm = np.random.permutation(N)
            for i in range(0, N, batch_size):
                X_batch = X_train[idx_perm[i:i+batch_size]]
                Y_batch = Y_train[idx_perm[i:i+batch_size]]
                H1_dropout, Y_prob, mask, X_fc, conv_out, conv_cache, pool_cache = self.forward_batch(X_batch, train_mode)
                delta2 = (Y_prob - self.one_hot(Y_batch, self.C)) / batch_size
                dW2 = H1_dropout.T @ delta2
                db2 = np.sum(delta2, axis=0)
                delta_H1 = delta2 @ self.W2.T
                if train_mode: delta_H1 *= mask
                dW1 = X_fc.T @ delta_H1
                db1 = np.sum(delta_H1, axis=0)
                dX_fc = delta_H1 @ self.W1.T
                dpool_out = dX_fc.reshape(pool_cache[0].shape[0], self.num_filters, pooled_size, pooled_size)
                dH_conv = self.pool_backward(dpool_out, pool_cache)
                delta_conv = dH_conv * self.relu_grad(conv_out)
                dX_input, dF, db_conv = self.conv_backward_batch(delta_conv, conv_cache)
                self.update_params([dW1, db1, dW2, db2, dF, db_conv])
            train_acc = self.accuracy(self.forward_batch(X_train[:5000], train_mode=False)[1], Y_train[:5000])
            test_acc = self.accuracy(self.forward_batch(X_test, train_mode=False)[1], Y_test)
            loss = self.cross_entropy_loss(self.forward_batch(X_train[:5000], train_mode=False)[1], Y_train[:5000])
            print(f"Epoch {epoch+1}/{epochs} - Loss: {loss:.4f} - Train Acc: {train_acc:.4f} - Test Acc: {test_acc:.4f}")

    def save_params(self, file_name="mnist_params.npz"):
        np.savez(file_name, W1=self.W1, b1=self.b1, W2=self.W2, b2=self.b2, F=self.F, b_conv=self.b_conv)

if __name__ == "__main__":
    cnn = SimpleCNN(in_channels=1)
    cnn.train(X_train, Y_train, X_test, Y_test, batch_size=100, epochs=30)
    cnn.save_params("mnist_params.npz")

