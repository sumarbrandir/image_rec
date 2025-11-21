import torch
import torch.nn as nn
import numpy as np

class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(16 * 14 * 14, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Net().to(device)
model.load_state_dict(torch.load('param.pth', map_location=device))
model.eval()

data = np.loadtxt('le4MNIST_X.txt')
data = data.reshape(-1, 1, 28, 28)
data = data / 255.0

data_tensor = torch.tensor(data, dtype=torch.float32).to(device)

with torch.no_grad():
    outputs = model(data_tensor)
    preds = outputs.argmax(dim=1).cpu().numpy()

np.savetxt('predictions.txt', preds, fmt='%d')
print("Predictions saved to predictions.txt")

