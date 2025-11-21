import numpy as np
from task6_refactored import SimpleCNN   # import your cnn class
import pickle

# load cifar 10 batch and reshape
def unpickle(file):
    with open(file, 'rb') as fo:
        data_dict = pickle.load(fo, encoding='bytes')
    X = np.array(data_dict[b'data']).reshape((-1, 3, 32, 32))
    Y = np.array(data_dict[b'labels'])
    return X, Y

# load a single sample for testing
X_train, Y_train = unpickle('./cifar-10-batches-py/data_batch_1')
X_sample = X_train[:1] / 255.0
Y_sample = Y_train[:1]

# load saved parameters from previous training
params_orig = np.load("cifar10_params_6.npz")
params_ref  = np.load("cifar10_params_6refactor.npz")

# initialize original cnn and assign parameters
cnn_orig = SimpleCNN()
cnn_orig.W1 = params_orig['W1'].copy()
cnn_orig.b1 = params_orig['b1'].copy()
cnn_orig.W2 = params_orig['W2'].copy()
cnn_orig.b2 = params_orig['b2'].copy()
cnn_orig.F  = params_orig['F'].copy()
cnn_orig.b_conv = params_orig['b_conv'].copy()

# initialize refactored cnn and assign parameters
cnn_ref = SimpleCNN()
cnn_ref.W1 = params_ref['W1'].copy()
cnn_ref.b1 = params_ref['b1'].copy()
cnn_ref.W2 = params_ref['W2'].copy()
cnn_ref.b2 = params_ref['b2'].copy()
cnn_ref.F  = params_ref['F'].copy()
cnn_ref.b_conv = params_ref['b_conv'].copy()

# forward pass the sample through both cnns
Y_out_orig = cnn_orig.forward_batch(X_sample, train_mode=False)[1]
Y_out_ref  = cnn_ref.forward_batch(X_sample, train_mode=False)[1]

# print outputs for comparison
print("Original output:\n", Y_out_orig)
print("Refactored output:\n", Y_out_ref)

# compute maximum difference to check if outputs match
diff = np.max(np.abs(Y_out_orig - Y_out_ref))
print("\nMax diff:", diff)

