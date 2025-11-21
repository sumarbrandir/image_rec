import numpy as np
import pickle

activation = "relu"  # activation function type
train_mode = True    # whether dropout is applied

# load cifar-10 data batch
def unpickle(file):
    with open(file, 'rb') as fo:
        dict = pickle.load(fo, encoding='bytes')
    X = np.array(dict[b'data']).reshape((-1, 3, 32, 32))  # reshape to 3-channel color images
    Y = np.array(dict[b'labels'])
    return X, Y

# load all 5 training batches
X_train_all, Y_train_all = [], []
for i in range(1, 6):
    file = f'./cifar-10-batches-py/data_batch_{i}'
    X, Y = unpickle(file)
    X_train_all.append(X)
    Y_train_all.append(Y)

# combine all batches into one dataset
X_train = np.concatenate(X_train_all)
Y_train = np.concatenate(Y_train_all)

# load test batch
X_test, Y_test = unpickle("./cifar-10-batches-py/test_batch")

# normalize image pixel values to [0, 1]
X_train = X_train / 255.0  # scale rgb values
X_test = X_test / 255.0

# hyperparameters
M = 200          # hidden layer size
C = 10           # number of output classes
B = 100          # mini-batch size
eta = 0.001      # learning rate
eps = 1e-8
rms_rho = 0.9
dropout_rho = 0.5  # dropout probability
epochs = 5
np.random.seed(42)

# model parameters initialization
in_channels = 3  # rgb input channels for color images
num_filters = 16     # number of convolutional filters
filter_size = 3      # small 2d filters slide across image

# convolution layer weights and biases
F = np.random.randn(num_filters, in_channels, filter_size, filter_size) * np.sqrt(2.0/(in_channels*filter_size*filter_size))  # filters learn spatial and channel patterns
b_conv = np.zeros(num_filters)  # bias per filter

# fully-connected layers
W1 = np.random.randn(num_filters*32*32, M) * np.sqrt(2.0/(num_filters*32*32))  # flatten conv output
b1 = np.zeros(M)
W2 = np.random.randn(M, C) * np.sqrt(2.0/M)
b2 = np.zeros(C)

# rmsprop accumulators for adaptive learning rate
h_W1 = np.zeros_like(W1)
h_b1 = np.zeros_like(b1)
h_W2 = np.zeros_like(W2)
h_b2 = np.zeros_like(b2)
h_F = np.zeros_like(F)
h_b_conv = np.zeros_like(b_conv)

# activation and utility functions
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

def relu(z):
    return np.maximum(0, z)

def relu_grad(z):
    return (z > 0).astype(float)

def softmax_batch(Z):
    exp_Z = np.exp(Z - np.max(Z, axis=1, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=1, keepdims=True)

def cross_entropy_loss(Y_prob, Y_true):
    B = Y_true.shape[0]
    eps = 1e-12
    probs = Y_prob[np.arange(B), Y_true]
    return -np.mean(np.log(probs + eps))

def accuracy(Y_prob, Y_true):
    preds = np.argmax(Y_prob, axis=1)
    return np.mean(preds == Y_true)

def one_hot(Y, C):
    return np.eye(C)[Y]

def dropout(H, rho, train_mode=True):
    if train_mode:
        mask = (np.random.rand(*H.shape) > rho).astype(float)
        H_dropout = H * mask
        return H_dropout, mask
    else:
        return H * (1 - rho), None

# convert multi-channel image patches into columns for efficient convolution
def im2col(X, R, stride=1, pad=0):
    B, C, H, W = X.shape
    H_out = (H + 2*pad - R)//stride + 1
    W_out = (W + 2*pad - R)//stride + 1
    X_padded = np.pad(X, ((0,0),(0,0),(pad,pad),(pad,pad)), mode='constant')  # padding keeps size
    cols = np.zeros((C*R*R, B*H_out*W_out))
    col_idx = 0
    for b in range(B):
        for i in range(0, H + 2*pad - R + 1, stride):
            for j in range(0, W + 2*pad - R + 1, stride):
                patch = X_padded[b, :, i:i+R, j:j+R].reshape(-1)
                cols[:, col_idx] = patch  # flatten local patch
                col_idx += 1
    return cols, H_out, W_out

# convolution forward pass for color images
def conv_forward_batch(X, F, b_conv, stride=1):
    B, C, H, W = X.shape
    K, _, R, _ = F.shape
    pad = R // 2  # padding keeps spatial size
    W_col = F.reshape(K, -1)  # flatten filter weights
    X_col, out_h, out_w = im2col(X, R, stride, pad)
    out_col = W_col @ X_col + b_conv[:, None]  # multiply and sum over rgb channels
    out = out_col.reshape(K, B, out_h, out_w).transpose(1,0,2,3)
    cache = (X, F, b_conv, X_col, out_h, out_w, stride, pad)
    return out, cache

# convolution backward pass computes gradients for rgb filters and bias
def conv_backward_batch(dout, cache):
    X, F, b_conv, X_col, out_h, out_w, stride, pad = cache
    B, C, H, W = X.shape
    K, _, R, _ = F.shape
    dout_col = dout.transpose(1,0,2,3).reshape(K, -1)
    dF = dout_col @ X_col.T  # gradient wrt filter weights
    dF = dF.reshape(F.shape)
    db_conv = np.sum(dout_col, axis=1)
    W_col = F.reshape(K, -1)
    dX_col = W_col.T @ dout_col
    dX = np.zeros((B, C, H + 2*pad, W + 2*pad))
    col_idx = 0
    for b in range(B):
        for i in range(0, H + 2*pad - R + 1, stride):
            for j in range(0, W + 2*pad - R + 1, stride):
                patch = dX_col[:, col_idx].reshape(C, R, R)
                dX[b, :, i:i+R, j:j+R] += patch
                col_idx += 1
    if pad > 0:
        dX = dX[:, :, pad:-pad, pad:-pad]
    return dX, dF, db_conv

# complete forward pass: convolution preserves image structure before flattening
def forward_batch(X_batch, W1, b1, W2, b2, activation="relu", dropout_rho=0.2, train_mode=True):
    conv_out, conv_cache = conv_forward_batch(X_batch, F, b_conv, stride=1)
    H_conv = relu(conv_out) if activation == "relu" else sigmoid(conv_out)  # activation applied per pixel
    X_fc = H_conv.reshape(X_batch.shape[0], -1)  # flatten for dense layers
    H1 = X_fc @ W1 + b1
    H1_dropout, mask = dropout(H1, dropout_rho, train_mode)
    Z2 = H1_dropout @ W2 + b2
    Y_prob = softmax_batch(Z2)
    return H1_dropout, Y_prob, mask, X_fc, conv_out, conv_cache

# training loop
N = X_train.shape[0]
for epoch in range(epochs):
    idx_perm = np.random.permutation(N)
    X_train_shuffled = X_train[idx_perm]
    Y_train_shuffled = Y_train[idx_perm]
    epoch_loss = 0

    for i in range(0, N, B):
        X_batch = X_train_shuffled[i:i+B]
        Y_batch = Y_train_shuffled[i:i+B]
        
        # forward pass
        H1_dropout, Y_prob, mask, X_fc, conv_out, conv_cache = forward_batch(
            X_batch, W1, b1, W2, b2, activation, dropout_rho, train_mode
        )
        
        # backward pass computes filter gradients using rgb convolution math
        Y_one_hot = one_hot(Y_batch, C)
        delta2 = (Y_prob - Y_one_hot) / B
        dW2 = H1_dropout.T @ delta2
        db2 = np.sum(delta2, axis=0)
        
        delta_H1 = delta2 @ W2.T
        if train_mode: 
            delta_H1 *= mask
        dW1 = X_fc.T @ delta_H1
        db1 = np.sum(delta_H1, axis=0)
        
        dX_fc = delta_H1 @ W1.T
        dH_conv = dX_fc.reshape(conv_out.shape)
        delta_conv = dH_conv * relu_grad(conv_out)

        dX_input, dF, db_conv = conv_backward_batch(delta_conv, conv_cache)

        # update weights and filters using rmsprop
        for param, grad, h in zip(
            [W1, b1, W2, b2, F, b_conv],
            [dW1, db1, dW2, db2, dF, db_conv],
            [h_W1, h_b1, h_W2, h_b2, h_F, h_b_conv]
        ):
            h[:] = rms_rho*h + (1-rms_rho)*(grad**2)
            param -= eta / np.sqrt(h + eps) * grad

        if i % 5000 == 0:
            print(f"processed {i}/{N} samples")

        epoch_loss += cross_entropy_loss(Y_prob, Y_batch) * X_batch.shape[0]
    epoch_loss /= N

    # evaluation after each epoch
    _, Y_train_prob, _, _, _, _ = forward_batch(X_train, W1, b1, W2, b2, activation, dropout_rho, train_mode=False)
    _, Y_test_prob, _, _, _, _ = forward_batch(X_test, W1, b1, W2, b2, activation, dropout_rho, train_mode=False)
    train_acc = accuracy(Y_train_prob, Y_train)
    test_acc = accuracy(Y_test_prob, Y_test)
    print(f"epoch {epoch+1}/{epochs} - loss: {epoch_loss:.4f} - train acc: {train_acc:.4f} - test acc: {test_acc:.4f}")

# save trained parameters
np.savez("cifar10_params_5.npz", W1=W1, b1=b1, W2=W2, b2=b2, F=F, b_conv=b_conv)  # save learned rgb filters and weights

