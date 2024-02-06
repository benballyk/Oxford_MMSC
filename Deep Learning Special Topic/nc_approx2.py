import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# Define the neural network class
class SimpleNN(nn.Module):
    def __init__(self, bound_weights, output_activation):
        super(SimpleNN, self).__init__()

        # Define the layers
        self.layer1 = nn.Linear(1, 100)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(100, 1)
        self.output_activation = output_activation
        self.bound_weights = bound_weights

    def forward(self, x):
        # Forward pass
        x = self.relu(self.layer1(x))
        #x = self.layer2(x)

        if self.bound_weights:
            x = torch.sqrt(torch.sum(x**2))  # Apply exponential to bound weights between 1 and infinity

        x = self.output_activation(x)
        return x

# Custom activation function (change this if needed)
def custom_activation(x):
    return x  # Example: Custom activation as identity function

# Create an instance of the network
model = SimpleNN(bound_weights=True, output_activation=custom_activation)

# Define a simple dataset (y = sqrt(x))
data_size = 500
x_data = torch.rand((data_size, 1)) * 20  # Random values between 0 and 50
y_data = torch.sqrt(x_data)

# Define the loss function and optimizer
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Training loop
epochs = 2000
for epoch in range(epochs):
    # Forward pass
    y_pred = model(x_data)

    # Compute the loss
    loss = criterion(y_pred, y_data)

    # Backward pass and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 100 == 0:
        print(f'Epoch [{epoch+1}/{epochs}], Loss: {loss.item():.4f}')

# Test the trained model
test_input = torch.tensor([[9]],dtype=torch.float32)
#test_input = torch.linspace(0, 10, steps=80, dtype=torch.float32).reshape(-1, 1)  # Test input value
predicted_output = model(test_input)
print(predicted_output)

# Plotting results
plt.plot(test_input.numpy(), torch.sqrt(test_input), label='y=$\sqrt{x}$')
plt.plot(test_input.numpy(), predicted_output.detach().numpy(), label='Model Output')
plt.legend()
plt.show()
