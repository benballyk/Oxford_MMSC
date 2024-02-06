import torch
import torch.nn as nn
import torch.optim as optim
import torchvision 
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np
import torch.nn.functional as F
    
# Define neural network
class ConvoNet(nn.Module):
    def __init__(self):
        super(ConvoNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 10, kernel_size=5)
        self.conv2 = nn.Conv2d(10, 20, kernel_size=5)
        self.conv2_drop = nn.Dropout2d()
        self.fc1 = nn.Linear(20 * 4 * 4, 128) 
        self.fc2 = nn.Linear(128, 10)
        self.dropout = nn.Dropout(p=0.25)

    def forward(self, x):
        x = F.relu(F.max_pool2d(self.conv1(x), 2)) 
        x = F.relu(F.max_pool2d(self.conv2(x), 2))
        x = x.view(-1, 20 * 4 * 4) 
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# Load MNIST Dataset
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_dataset = torchvision.datasets.MNIST(root='./data', train=True, transform=transform, download=True)
test_dataset = torchvision.datasets.MNIST(root='./data', train=False, transform=transform, download=True)
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=False)

# Initialize the Neural Network, Loss Function, and Optimizer
model = ConvoNet()

# Define Loss Function
criterion = nn.CrossEntropyLoss()

# Define Optimizers and Schedulers
SGD_adapt_optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, nesterov=False)
#MOMENTUM

# Set lr's and gamma
gamma = 1.0
base_lr = 0.01/gamma
epoch_avg_lr = 0.0
epoch_sum_lr = 0.0
training_avg_lr = 0.0
adapt_lr = base_lr

# Training Loop Counters
num_epochs = 20
num_batches = 0

# Variables Used in Adaptive Parameter Calculations
current_grad = None
mag_curr_grad = 0.0
gg_avg = 0.0
gl_ema = 0.0
gl_ema_hat = 0.0
beta_1 = 0.9989
eps = 0.0000001

train_losses = []
test_losses = []
accuracies = []
learning_rates = []

SGD_adapt_optimizer.step()  # Update parameters before calculating first adapt_lr

for epoch in range(num_epochs):

    # Update base_lr
    base_lr = base_lr * gamma
    # Training
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    for batch_idx, (inputs, labels) in enumerate(train_loader):
        SGD_adapt_optimizer.zero_grad()
        num_batches = num_batches + 1

        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()

        # Calculate SGD Adaptive learning rate
        current_grad = torch.cat([param.grad.view(-1) for param in model.parameters()])
        mag_curr_grad = torch.norm(current_grad)
        gg_avg = gg_avg + mag_curr_grad
        gl_ema = beta_1 * gl_ema + (1.0 - beta_1) * mag_curr_grad    
        gl_ema_hat = gl_ema / (1.0 - torch.pow(torch.tensor(beta_1), num_batches))
        #adapt_lr = base_lr * (gl_ema_hat / (gg_avg/num_batches + eps))**2

        adapt_lr = base_lr  # This model is optimizing with MOMENTUM

        SGD_adapt_optimizer.param_groups[0]['lr'] = adapt_lr
        learning_rates.append(adapt_lr)

        SGD_adapt_optimizer.step()  # Update parameters after calculating adapt_lr
        running_loss += loss.item()

        epoch_sum_lr = epoch_sum_lr + adapt_lr

        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    # Calculate accuracy after training
    accuracy = correct / total
    accuracies.append(accuracy)

    avg_train_loss = running_loss / len(train_loader)
    train_losses.append(avg_train_loss)

    # Testing
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            test_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    avg_test_loss = test_loss / len(test_loader)
    test_losses.append(avg_test_loss)

    # Calculate Average Learning Rates
    epoch_avg_lr = epoch_sum_lr / (batch_idx+1)
    training_avg_lr = training_avg_lr + epoch_sum_lr / (batch_idx+1) / num_epochs
    epoch_sum_lr = 0.0

    # Print Epoch results
    print(f'Ep {epoch + 1}/{num_epochs}, Ba {num_batches}, Tr Loss: {avg_train_loss:.4f}, Te Loss: {avg_test_loss:.4f}, Acc: {accuracy:.4f}, LR {SGD_adapt_optimizer.param_groups[0]["lr"]:.8f}, Av_LR Ep: {epoch_avg_lr:.6f}, {(num_batches * gl_ema_hat / gg_avg)**2:.6f}, {gl_ema_hat:.6f}, {gg_avg / num_batches:.6f}')

# Plot training and testing loss vs epoch
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(range(1, num_epochs + 1), train_losses, label='Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss vs Epoch')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(range(1, num_epochs + 1), test_losses, label='Testing Loss', color='orange')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Testing Loss vs Epoch')
plt.legend()

plt.subplot(1, 3, 3)
plt.plot(range(1, num_epochs + 1), accuracies, label='Accuracy', color='green')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.title('Accuracy vs Epoch')
plt.legend()

plt.tight_layout()
plt.savefig('plot.png')
plt.show()
