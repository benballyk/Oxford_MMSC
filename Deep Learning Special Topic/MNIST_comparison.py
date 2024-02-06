import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import numpy as np

# Define a simple feedforward neural network
class SimpleNN(nn.Module):
    def __init__(self):
        super(SimpleNN, self).__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 10)
        #self.relu = nn.ReLU()      #Another layer
        #self.fc3 = nn.Linear(128,10)

    def forward(self, x):
        x = x.view(-1, 28 * 28)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        #x = self.relu(self.fc2(x))
        #x = self.fc3(x)
        return x

# Custom optimizer function (you can replace this with any PyTorch optimizer)
def custom_optimizer(parameters, learning_rate,Nesterov=False,momentum=0):
    return optim.SGD(parameters, lr=learning_rate,nesterov=Nesterov,momentum=momentum)

# Training function
def train_model(model, train_loader, test_loader, criterion, optimizer, num_epochs, scheduler=None):
    train_losses = []   #assumes we will plot loss vs epochs
    test_losses = []
    total_batches = len(train_loader)
    iteration_counter = 0
    epoch_counter = 0

    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0

        for inputs, labels in train_loader:
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            if scheduler:
                scheduler.step()
            lr = optimizer.param_groups[0]["lr"]

            epoch_loss += loss.item()
            iteration_counter += 1

            if iteration_counter % 100 == 0:  # Adjust the interval for printing
                print(f"Iteration {iteration_counter}/{total_batches * num_epochs}, Loss: {loss.item()}")
                print(f"Epoch {epoch_counter + 1}: SGD lr {lr}")

        # Average loss over the epoch
        avg_epoch_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_epoch_loss)
        #train_losses[epoch] = avg_epoch_loss
        epoch_counter += 1
        print(f"Epoch {epoch_counter}, Average Loss: {avg_epoch_loss}")

        # Evaluate on the test set
        model.eval()
        test_loss = 0.0
        for inputs, labels in test_loader:
            outputs = model(inputs)
            test_loss += criterion(outputs, labels).item()

        avg_test_loss = test_loss / len(test_loader)
        test_losses.append(avg_test_loss)
        print(f"Epoch {epoch_counter}, Average Test Loss: {avg_test_loss}")

    return train_losses

# Load MNIST dataset
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_dataset = datasets.MNIST(root='./data', train=True, transform=transform, download=False)
train_loader = DataLoader(dataset=train_dataset, batch_size=64, shuffle=True)

test_dataset = datasets.MNIST(root='./data', train=False, transform=transform, download=True)
test_loader = DataLoader(dataset=test_dataset, batch_size=64, shuffle=True)

# Initialize model, optimizer, and loss function
model = SimpleNN()
learning_rate = 0.04
custom_optimizer_sgd = custom_optimizer(model.parameters(), learning_rate)
custom_optimizer_nest = custom_optimizer(model.parameters(), learning_rate,Nesterov=True,momentum=0.9)
adam = optim.Adam(model.parameters(),0.001)
scheduler = optim.lr_scheduler.StepLR(custom_optimizer_sgd, step_size=500, gamma=0.1)
criterion = nn.CrossEntropyLoss()

# Number of epochs for training
num_epochs = 3

# Train the model using the custom optimizer
custom_losses = train_model(model, train_loader, criterion, custom_optimizer_sgd, num_epochs, scheduler)
nest_losses = train_model(model, train_loader, criterion, custom_optimizer_nest, num_epochs, scheduler)
adam_losses = train_model(model, train_loader, criterion, adam, num_epochs)

plt.plot(range(1, len(custom_losses) + 1), custom_losses, label='SGD with Scheduler')
plt.plot(range(1, len(adam_losses) + 1), adam_losses, label='Adam Optimizer')
plt.plot(range(1, len(nest_losses) + 1), nest_losses, label='Nesterov with Scheduler')
plt.xlabel('Minibatch Number')
plt.ylabel('Training Loss')
plt.title('Training Loss vs Minibatch Number')
plt.legend()
plt.show()