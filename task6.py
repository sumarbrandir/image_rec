import numpy as np
import pickle

# set hyperparameters
activation = "relu"
train_mode = True
M = 200
C = 10
B = 100
eta = 0.001
eps = 1e-8
rms_rho = 0.9
dropout_rho = 0.5
epochs = 10
np.random.seed(42)

# define input channels and convolution parameters
in_channels = 3
num_filters = 16
filter_size = 3
pool_d = 2
pool_stride = 2

# function to load cifar10 batch files
def unpickle(file):
    with open(file, 'rb') as fo:
        data_dict = pickle.load(fo, encoding='bytes')
    X = np.array(data_dict[b'data']).reshape((-1, 3, 32, 32))
    Y = np.array(data_dict[b'labels'])
    return X, Y

# load all training batches
X_train_all = [unpickle(f'./cifar-10-batches-py/data_batch_{i}')[0] for i in range(1, 6)]
Y_train_all = [unpickle(f'./cifar-10-batches-py/data_batch_{i}')[1] for i in range(1, 6)]

# concatenate training data
X_train = np.concatenate(X_train_all)
Y_train = np.concatenate(Y_train_all)

# load test data
X_test, Y_test = unpickle("./cifar-10-batches-py/test_batch")

# normalize input data
X_train = X_train / 255.0
X_test = X_test / 255.0

# initialize convolution weights and biases
F = np.random.randn(num_filters, in_channels, filter_size, filter_size) * np.sqrt(2.0 / (in_channels * filter_size * filter_size))
b_conv = np.zeros(num_filters)

# compute pooled output size
pooled_size = 32 // pool_stride

# initialize fully connected layer weights and biases
W1 = np.random.randn(num_filters * pooled_size * pooled_size, M) * np.sqrt(2.0 / (num_filters * pooled_size * pooled_size))
b1 = np.zeros(M)
W2 = np.random.randn(M, C) * np.sqrt(2.0 / M)
b2 = np.zeros(C)

# initialize rmsprop histories
h_W1, h_b1, h_W2, h_b2, h_F, h_b_conv = (np.zeros_like(p) for p in [W1, b1, W2, b2, F, b_conv])

# define activation functions and their gradients
def relu(z): return np.maximum(0, z)
def relu_grad(z): return (z > 0).astype(float)

# define softmax function for batch
def softmax_batch(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

# cross entropy loss function
def cross_entropy_loss(Y_prob, Y_true):
    return -np.mean(np.log(Y_prob[np.arange(len(Y_true)), Y_true] + 1e-12))

# compute accuracy
def accuracy(Y_prob, Y_true): return np.mean(np.argmax(Y_prob, axis=1) == Y_true)

# convert labels to one hot encoding
def one_hot(Y, C): return np.eye(C)[Y]

# apply dropout to hidden activations
def dropout(H, rho, train_mode=True):
    if train_mode:
        mask = (np.random.rand(*H.shape) > rho) / (1.0 - rho)
        return H * mask, mask
    return H, None

# max pooling forward pass
def pool_forward(x, pool_d, stride):
    b, k, h, w = x.shape
    x_reshaped = x.reshape(b, k, h // pool_d, pool_d, w // pool_d, pool_d)
    y = x_reshaped.max(axis=(3, 5))
    return y, (x, pool_d, stride)

# max pooling backward pass
def pool_backward(dout, cache):
    x, pool_d, stride = cache
    y_fwd, _ = pool_forward(x, pool_d, stride)
    y_upsampled = y_fwd.repeat(pool_d, axis=2).repeat(pool_d, axis=3)
    mask = (x == y_upsampled)
    dout_upsampled = dout.repeat(pool_d, axis=2).repeat(pool_d, axis=3)
    return dout_upsampled * mask

# convolution forward pass
def conv_forward_batch(X, F, b_conv, stride=1):
    B, C, H, W = X.shape
    K, _, R, _ = F.shape
    pad = R // 2
    H_out, W_out = (H + 2 * pad - R) // stride + 1, (W + 2 * pad - R) // stride + 1
    X_padded = np.pad(X, ((0,0),(0,0),(pad,pad),(pad,pad)), 'constant')
    shape = (C, R, R, B, H_out, W_out)
    strides = (*X_padded.strides[1:], X_padded.strides[0], stride*X_padded.strides[2], stride*X_padded.strides[3])
    X_col = np.lib.stride_tricks.as_strided(X_padded, shape=shape, strides=strides).reshape(C*R*R, B*H_out*W_out)
    out_col = F.reshape(K, -1) @ X_col + b_conv[:, None]
    out = out_col.reshape(K, B, H_out, W_out).transpose(1, 0, 2, 3)
    return out, (X, F, b_conv, X_col, stride, pad)

# convolution backward pass
def conv_backward_batch(dout, cache):
    X, F, b_conv, X_col, stride, pad = cache
    B, C, H, W = X.shape
    K, _, R, _ = F.shape
    dout_col = dout.transpose(1, 0, 2, 3).reshape(K, -1)
    dF = (dout_col @ X_col.T).reshape(F.shape)
    db_conv = np.sum(dout_col, axis=1)
    dX_col = F.reshape(K, -1).T @ dout_col
    dX = np.zeros((B, C, H + 2*pad, W + 2*pad), dtype=dX_col.dtype)
    H_out = (H + 2 * pad - R) // stride + 1
    W_out = (W + 2 * pad - R) // stride + 1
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

# full forward pass for batch
def forward_batch(X_batch, W1, b1, W2, b2, train_mode=True):
    conv_out, conv_cache = conv_forward_batch(X_batch, F, b_conv, stride=1)
    H_conv = relu(conv_out)
    pool_out, pool_cache = pool_forward(H_conv, pool_d, pool_stride)
    X_fc = pool_out.reshape(X_batch.shape[0], -1)
    H1 = X_fc @ W1 + b1
    H1_dropout, mask = dropout(H1, dropout_rho, train_mode)
    Z2 = H1_dropout @ W2 + b2
    Y_prob = softmax_batch(Z2)
    return H1_dropout, Y_prob, mask, X_fc, conv_out, conv_cache, pool_cache

N = X_train.shape[0]
for epoch in range(epochs):
    idx_perm = np.random.permutation(N)  # shuffle training data
    for i in range(0, N, B):
        X_batch = X_train[idx_perm[i:i + B]]
        Y_batch = Y_train[idx_perm[i:i + B]]

        # forward pass through conv relu pool fc layers with dropout
        H1_dropout, Y_prob, mask, X_fc, conv_out, conv_cache, pool_cache = forward_batch(X_batch, W1, b1, W2, b2)
        
        # compute output gradient and backprop through fc layers
        delta2 = (Y_prob - one_hot(Y_batch, C)) / B
        dW2 = H1_dropout.T @ delta2
        db2 = np.sum(delta2, axis=0)
        delta_H1 = delta2 @ W2.T
        if train_mode: delta_H1 *= mask
        dW1 = X_fc.T @ delta_H1
        db1 = np.sum(delta_H1, axis=0)

        # backprop through pooling and convolution layers
        dX_fc = delta_H1 @ W1.T
        dpool_out = dX_fc.reshape(pool_cache[0].shape[0], num_filters, pooled_size, pooled_size)
        dH_conv = pool_backward(dpool_out, pool_cache)
        delta_conv = dH_conv * relu_grad(conv_out)
        dX_input, dF, db_conv = conv_backward_batch(delta_conv, conv_cache)

        # update parameters using rmsprop
        params = [W1, b1, W2, b2, F, b_conv]
        grads = [dW1, db1, dW2, db2, dF, db_conv]
        histories = [h_W1, h_b1, h_W2, h_b2, h_F, h_b_conv]
        for param, grad, h in zip(params, grads, histories):
            h[:] = rms_rho * h + (1 - rms_rho) * (grad ** 2)
            param -= eta / np.sqrt(h + eps) * grad

    # evaluate training and test accuracy after each epoch
    train_acc = accuracy(forward_batch(X_train[:5000], W1, b1, W2, b2, train_mode=False)[1], Y_train[:5000])
    test_acc = accuracy(forward_batch(X_test, W1, b1, W2, b2, train_mode=False)[1], Y_test)
    loss = cross_entropy_loss(forward_batch(X_train[:5000], W1, b1, W2, b2, train_mode=False)[1], Y_train[:5000])
    print(f"Epoch {epoch + 1}/{epochs} - Loss: {loss:.4f} - Train Acc: {train_acc:.4f} - Test Acc: {test_acc:.4f}")


# save trained parameters
np.savez("cifar10_params_6.npz", W1=W1, b1=b1, W2=W2, b2=b2, F=F, b_conv=b_conv)

