import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# Define the neural network class
class SimpleNN(nn.Module):
    def __init__(self, conv_type, output_activation):
        super(SimpleNN, self).__init__()

        # Define the layers
        self.layer1 = nn.Linear(1, 30)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(30, 1)
        self.output_activation = output_activation
        self.conv_type = conv_type

    def forward(self, x):
        # Forward pass
        x = self.relu(self.layer1(x))

        if self.conv_type == "Sin":
            #x = torch.sum(-x**2+3, dim=1, keepdim=True)  # mx+b is convex and nondecreasing for m>0!! ie it shouldnt work
            x = torch.sum(torch.sin(x), dim=1, keepdim=True)  #Non-convex Oscillitory Function, WORKS
        elif self.conv_type == "X":
            x = torch.sum(torch.abs(x), dim=1, keepdim=True)
        elif self.conv_type == "Reg":
            x = self.layer2(x)  # Regular linear transformation

        x = self.output_activation(x)
        return x

# Custom activation function (change this if needed)
def custom_activation(x):
    return torch.relu(x)  # Example: Custom activation as identity function

# Create an instance of the network with sum of squared activations
model_regular = SimpleNN(conv_type="Reg", output_activation=custom_activation)
model_conv = SimpleNN(conv_type="X", output_activation=custom_activation)
model_nc = SimpleNN(conv_type="Sin", output_activation=custom_activation)


# Define a simple dataset (y = sqrt(x))
data_size = 1000
x_data = torch.rand((data_size, 1)) * 20  # Random values between 0 and 50
y_data = torch.sqrt(x_data)

# Define the loss function and optimizer
criterion = nn.MSELoss()
optimizer_conv = optim.Adam(model_conv.parameters(), lr=0.01)
optimizer_reg = optim.Adam(model_regular.parameters(), lr=0.01)
optimizer_nc = optim.Adam(model_nc.parameters(), lr=0.01)

# Training loop for sum of squared activations model
epochs = 6000
for epoch in range(epochs):
    # Forward pass
    y_pred_conv = model_conv(x_data)

    # Compute the loss
    loss_conv = criterion(y_pred_conv, y_data)

    # Backward pass and optimization
    optimizer_conv.zero_grad()
    loss_conv.backward()
    optimizer_conv.step()

    if (epoch + 1) % 100 == 0:
        print(f'Conv Epoch [{epoch+1}/{epochs}], Loss: {loss_conv.item():.4f}')

# Training loop for regular linear transformation model
for epoch in range(epochs):
    # Forward pass
    y_pred_reg = model_regular(x_data)

    # Compute the loss
    loss_reg = criterion(y_pred_reg, y_data)

    # Backward pass and optimization
    optimizer_reg.zero_grad()
    loss_reg.backward()
    optimizer_reg.step()

    if (epoch + 1) % 100 == 0:
        print(f'Reg Epoch [{epoch+1}/{epochs}], Loss: {loss_reg.item():.4f}')

for epoch in range(epochs):
    # Forward pass
    y_pred_nc = model_nc(x_data)

    # Compute the loss
    loss_nc = criterion(y_pred_nc, y_data)

    # Backward pass and optimization
    optimizer_nc.zero_grad()
    loss_nc.backward()
    optimizer_nc.step()

    if (epoch + 1) % 100 == 0:
        print(f'NC Epoch [{epoch+1}/{epochs}], Loss: {loss_nc.item():.4f}')

print(model_regular(torch.tensor([3],dtype=torch.float32)))

# Test the trained models
test_input = torch.linspace(0.5, 10, steps=80, dtype=torch.float32).reshape(-1, 1)  # Test input value
predicted_output_conv = model_conv(test_input)
predicted_output_reg = model_regular(test_input)
predicted_output_nc = model_nc(test_input)

# Plotting results
plt.plot(test_input.numpy()[::5], torch.sqrt(test_input)[::5], label='y=$\sqrt{x}$', marker='*',linestyle='none',color='black')
plt.plot(test_input.numpy(), predicted_output_conv.detach().numpy(), label='Convex Non-Decreasing Final Transformation',color='red',linestyle='dashed')
plt.plot(test_input.numpy(), predicted_output_reg.detach().numpy(), label='Final Transformation with Trained Weights, Biases',color='green')
plt.plot(test_input.numpy(), predicted_output_nc.detach().numpy(), label='Non-Convex Final Transformation',linestyle='dashdot',color='blue')
plt.legend()
plt.xlabel("X")
plt.ylabel("Y")
plt.grid()
plt.show()



original_weight = model_conv.layer1.weight.data[0,0].item()  # Save original weight
original_weight_nc = model_nc.layer1.weight.data[0,0].item()  # Save original weight
original_weight_reg = model_regular.layer1.weight.data[0,0].item()  # Save original weight

weight_values = np.linspace(-0.3, 0.3, 100)  # Range of weight values
losses = []
losses_nc = []
losses_reg = []

for w in weight_values:
    model_conv.layer1.weight.data[0,0] = torch.tensor(w)
    model_nc.layer1.weight.data[0,0] = torch.tensor(w)
    model_regular.layer1.weight.data[0,0] = torch.tensor(w)
    with torch.no_grad():
        y_pred = model_conv(x_data)
        loss = criterion(y_pred, y_data)
        losses.append(loss.item())

        y_pred_nc = model_nc(x_data)
        loss_nc = criterion(y_pred_nc, y_data)
        losses_nc.append(loss_nc.item())  

        y_pred_reg = model_regular(x_data)
        loss_reg = criterion(y_pred_reg, y_data)
        losses_reg.append(loss_reg.item())        

# Restore the original weight
model_conv.layer1.weight.data[0,0] = torch.tensor(original_weight)
model_nc.layer1.weight.data[0,0] = torch.tensor(original_weight_nc)
model_regular.layer1.weight.data[0,0] = torch.tensor(original_weight_nc)


# Plotting
plt.figure(figsize=(6,5))
plt.plot(weight_values, losses,linestyle="--",label="Convex Final Layer",color="red")
plt.plot(weight_values, losses_nc, label="Non-Convex Final Layer",linestyle='--',color="blue")
plt.plot(weight_values, losses_reg, label="Standard Final Layer",color="green")
plt.xlabel('First-layer Weight Value in Position 0')
plt.ylabel('MSE Loss')
plt.legend()
plt.grid()
plt.show()



