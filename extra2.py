import torch
import torch.nn as nn
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from torch.utils.data import Subset

# load mnist dataset without augmentation
train_dataset = datasets.MNIST(root='./data', train=True, transform=transforms.ToTensor(), download=True)
test_dataset = datasets.MNIST(root='./data', train=False, transform=transforms.ToTensor(), download=True)

batch_size = 128
train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

num_classes = 10

class Net_Overfit(nn.Module):
    def __init__(self):
        super(Net_Overfit, self).__init__()
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1), #number of filters increased to 32, no regularization
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(64 * 7 * 7, 1024), #large hidden layer (1024 units)
            nn.ReLU(),
            nn.Linear(1024, num_classes)
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = Net_Overfit().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# train the model and compute metrics
epochs = 20

for epoch in range(1, epochs + 1):
    model.train()
    train_loss = 0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

        predicted = outputs.argmax(1)
        correct_train += predicted.eq(labels).sum().item()
        total_train += labels.size(0)

    train_acc = correct_train / total_train * 100

    model.eval()
    test_loss = 0
    correct_test = 0
    total_test = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            predicted = outputs.argmax(1)
            correct_test += predicted.eq(labels).sum().item()
            total_test += labels.size(0)

    test_acc = correct_test / total_test * 100

    print(f'epoch {epoch}: '
          f'train loss={train_loss/len(train_loader):.4f}, train acc={train_acc:.2f}%, '
          f'test loss={test_loss/len(test_loader):.4f}, test acc={test_acc:.2f}%')

# save model
torch.save(model.state_dict(), 'param.pth')

# reload and visualize predictions
model = Net_Overfit().to(device)
model.load_state_dict(torch.load('param.pth', map_location=device))
model.eval()

plt.figure(figsize=(20, 10))
with torch.no_grad():
    for i in range(10):
        image, label = train_dataset[i]
        image_in = image.unsqueeze(dim=0).to(device)
        prediction = torch.argmax(model(image_in))
        ax = plt.subplot(1, 10, i + 1)
        plt.imshow(image.reshape(28, 28), cmap='gray')
        ax.axis('off')
        ax.set_title(f'label={label}\nprediction={prediction}')
plt.show()

