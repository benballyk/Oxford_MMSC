import numpy as np
import matplotlib.pyplot as plt

# Define the convex function
def convex_function(x, y):
    #return 0.5*x**2 + 1.5*y**2 - 0.4*x*y
    #return x**2 + y**2 + 1000*np.exp(-0.02*((x-5)**2 + (y-4)**2))
    # This trig fn works well
    return np.cos(x) * np.sin(y)

# Define the gradients of the convex function
def gradient(x, y):
    #grad_x = x - 0.4*y 
    #grad_y = 3.0 * y - 0.4*x 
    #grad_x = 2*x + 1000*(-0.04)*(x-5)*np.exp(-0.02*((x-5)**2 + (y-4)**2))
    #grad_y = 2*y + 1000*(-0.04)*(y-4)*np.exp(-0.02*((x-5)**2 + (y-4)**2))
    # This trig fn works well
    grad_x = -np.sin(x) * np.sin(y)
    grad_y = np.cos(x) * np.cos(y)
    return np.array([grad_x, grad_y])

# Function to perform optimization using different optimizers
def optimize(optimizer, initial_position, learning_rate=0.05, momentum=0.8, iterations=30):
    position = initial_position
    velocity = np.zeros_like(position)

    m_t = np.zeros_like(position)
    v_t = np.zeros_like(position)
    grad = np.zeros_like(position)      

    position = initial_position
    positions = [position]

    # Set lr's and gamma
    gamma = 1.0
    base_lr = 0.12/gamma
    lr_GD = 0.12
    # Variables Used in Adaptive Parameter Calculations
    mag_curr_grad = 0.0
    gg_avg = 0.0
    eps = 0.000001
    adapt_lr = base_lr

    for k in range(iterations):
        t = float(k+1)
        if optimizer=="Nesterov":
            # Compute gradient at the lookahead position
            lookahead_position = position + momentum * velocity
            grad = gradient(lookahead_position[0], lookahead_position[1])
            velocity = momentum * velocity - learning_rate * grad
            position = position + velocity
        elif optimizer=="Momentum":
            grad = gradient(position[0], position[1])
            velocity = momentum * velocity - learning_rate * grad
            position = position + velocity
        elif optimizer=="GD":
            grad = gradient(position[0], position[1])
            position = position - lr_GD * grad
            print(optimizer," Position, Grad: ", position, grad)
        elif optimizer=="SGD_adapt":
            grad = gradient(position[0], position[1])
            mag_curr_grad = np.linalg.norm(grad)
            gg_avg = gg_avg + mag_curr_grad
            #adapt_lr = base_lr * np.sqrt((mag_curr_grad / (gg_avg/t + eps)))
            #adapt_lr = base_lr * mag_curr_grad / (gg_avg/t + eps)
            adapt_lr = base_lr * (mag_curr_grad / (gg_avg/t + eps))**2
            position = position - adapt_lr * grad
            print(optimizer," Position, Grad: ", mag_curr_grad, adapt_lr, gg_avg/t, (mag_curr_grad / (gg_avg/t + eps)))
        if optimizer=="Nesterov_adapt":
            # Compute gradient at the lookahead position
            lookahead_position = position + momentum * velocity
            grad = gradient(lookahead_position[0], lookahead_position[1])
            mag_curr_grad = np.linalg.norm(grad)
            gg_avg = gg_avg + mag_curr_grad
            adapt_lr = learning_rate * (mag_curr_grad / (gg_avg/t + eps))**2
            velocity = momentum * velocity - adapt_lr * grad
            position = position + velocity
        elif optimizer=="Momentum_adapt":
            grad = gradient(position[0], position[1])
            mag_curr_grad = np.linalg.norm(grad)
            gg_avg = gg_avg + mag_curr_grad
            adapt_lr = learning_rate * (mag_curr_grad / (gg_avg/t + eps))**2
            velocity = momentum * velocity - adapt_lr * grad
            position = position + velocity
        elif optimizer=="Midpoint":
            # Compute gradient at the lookahead position
            lookahead_position = position + momentum * velocity
            grad = 0.5*gradient(lookahead_position[0], lookahead_position[1]) + 0.5*gradient(position[0], position[1])
            velocity = momentum * velocity - learning_rate * grad
            position = position + velocity
        elif optimizer=='SGD':
            evencounter = k%2
            eventrue = 0*(evencounter==0) + 1*(evencounter==0)
            grad = gradient(position[0], position[1])
            position = position - learning_rate * np.array([eventrue*grad[evencounter],(not eventrue)*grad[evencounter]])
        elif optimizer=='Theta':
            # Compute gradient at the lookahead position
            lookahead_position = position + momentum * velocity
            ahead_grad = gradient(lookahead_position[0], lookahead_position[1])
            current_grad = gradient(position[0], position[1])
            #grad_diff = ahead_grad - current_grad
            theta = momentum**k
            #theta = np.exp(-1*np.sqrt(grad_diff[0]**2 + grad_diff[1]**2))
            grad = (1-theta)*ahead_grad + (theta)*current_grad
            velocity = momentum * velocity - learning_rate * grad
            position = position + velocity
        elif optimizer == 'Adam':
            grad = gradient(position[0], position[1])
            t = t + 1  # Move the increment here
            m_t = momentum * m_t + (1 - momentum) * grad
            v_t = learning_rate * v_t + (1 - learning_rate) * grad**2
            m_t_hat = m_t / (1 - momentum**t)
            v_t_hat = v_t / (1 - learning_rate**t)
            position = position - learning_rate * m_t_hat / (np.sqrt(v_t_hat) + 0.000000001)

        positions.append(position)

    print(optimizer," Final Loss Value: ", convex_function(position[0],position[1]))
    return np.array(positions)

# Generate a meshgrid for the contour plot
#x = np.linspace(-10, 10, 100)
#y = np.linspace(-10, 10, 100)
# For trig fn
x = np.linspace(-0.5, 4, 100)
y = np.linspace(0.5, 2.5, 100)
X, Y = np.meshgrid(x, y)
Z = convex_function(X, Y)

# Plot the contour plot of the convex function
#plt.figure(figsize=(8, 8))
plt.figure(figsize=(6, 5))
contour = plt.contour(X, Y, Z, levels=20, cmap='viridis')
plt.clabel(contour, inline=True, fontsize=8)

# Define initial position
#initial_position_gd = np.array([2.5, (2.75**0.5)])
#initial_position_m = np.array([2, -(5**0.5)])
#initial_position_n = np.array([1, 8**(0.5)])
# For trig fn
initial_position = np.array([0.1, 1.5707])
#initial_position = np.array([4, 4])


# Optimize using different optimizers with distinct colors

gd_path = optimize("GD", 1.03*initial_position)
sgd_adapt_path = optimize("SGD_adapt", 0.97*initial_position)
#central_gd_path = optimize("centralGD", initial_position)
momentum_path = optimize("Momentum", 1.03*initial_position)
momentum_adapt_path = optimize("Momentum_adapt", 0.97*initial_position)
#midpoint_path = optimize("Midpoint", 0.99*initial_position)
nesterov_adapt_path = optimize("Nesterov_adapt", 0.97*initial_position)
nesterov_path = optimize("Nesterov", 1.03*initial_position)
#sgd_path = optimize("SGD", initial_position)
#theta_path = optimize("Theta", initial_position)
#adam_path = optimize("Adam", initial_position)

# Plot the optimization paths with distinct colors
#plt.plot(sgd_path[:, 0], sgd_path[:, 1], label='SGD', marker='o', color='orange',markersize=5)
plt.plot(3.14159,1.5708,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
#plt.plot(0,0,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
#plt.plot(central_gd_path[:, 0], central_gd_path[:, 1], label='centralGD', marker='o', color='orange',markersize=5)
#plt.plot(midpoint_path[:, 0], midpoint_path[:, 1], label='Midpoint', marker='o', color='cyan',markersize=5)
#plt.plot(theta_path[:, 0], theta_path[:, 1], label='theta', marker='o', color='black',markersize=5)
#plt.plot(adam_path[:, 0], adam_path[:, 1], label='Adam', marker='o', color='black',markersize=5)
#plt.plot(nesterov_path[:, 0], nesterov_path[:, 1], label='Nesterov', marker='o', color='blue',markersize=5)
#plt.plot(momentum_path[:, 0], momentum_path[:, 1], label='Momentum', marker='o', color='navy',markersize=5)
plt.plot(gd_path[:, 0], gd_path[:, 1], label='GD', marker='o', color='red',markersize=5)
#plt.plot(nesterov_adapt_path[:, 0], nesterov_adapt_path[:, 1], label='Nesterov_adapt', marker='o', color='purple',markersize=5)
#plt.plot(momentum_adapt_path[:, 0], momentum_adapt_path[:, 1], label='Momentum_adapt', marker='o', color='green',markersize=5)
plt.plot(sgd_adapt_path[:, 0], sgd_adapt_path[:, 1], label='GD_CONRAD', marker='o', color='orange',markersize=5)

# Set labels and legend
plt.xlabel('X')
plt.ylabel('Y')
#plt.title('Contour Plot with Various Optimization Paths')
plt.legend()

# Show the plot
plt.show()

# Generate a meshgrid for the contour plot
#x = np.linspace(-10, 10, 100)
#y = np.linspace(-10, 10, 100)
# For trig fn
x = np.linspace(-0.5, 4, 100)
y = np.linspace(0.5, 2.5, 100)
X, Y = np.meshgrid(x, y)
Z = convex_function(X, Y)

# Plot the contour plot of the convex function
#plt.figure(figsize=(8, 8))
plt.figure(figsize=(6, 5))
contour = plt.contour(X, Y, Z, levels=20, cmap='viridis')
plt.clabel(contour, inline=True, fontsize=8)

# Plot the optimization paths with distinct colors
#plt.plot(sgd_path[:, 0], sgd_path[:, 1], label='SGD', marker='o', color='orange',markersize=5)
plt.plot(3.14159,1.5708,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
#plt.plot(0,0,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
#plt.plot(central_gd_path[:, 0], central_gd_path[:, 1], label='centralGD', marker='o', color='orange',markersize=5)
#plt.plot(midpoint_path[:, 0], midpoint_path[:, 1], label='Midpoint', marker='o', color='cyan',markersize=5)
#plt.plot(theta_path[:, 0], theta_path[:, 1], label='theta', marker='o', color='black',markersize=5)
#plt.plot(adam_path[:, 0], adam_path[:, 1], label='Adam', marker='o', color='black',markersize=5)
#plt.plot(nesterov_path[:, 0], nesterov_path[:, 1], label='Nesterov', marker='o', color='blue',markersize=5)
plt.plot(momentum_path[:, 0], momentum_path[:, 1], label='Polyak', marker='o', color='navy',markersize=5)
#plt.plot(gd_path[:, 0], gd_path[:, 1], label='GD', marker='o', color='red',markersize=5)
#plt.plot(nesterov_adapt_path[:, 0], nesterov_adapt_path[:, 1], label='Nesterov_adapt', marker='o', color='purple',markersize=5)
plt.plot(momentum_adapt_path[:, 0], momentum_adapt_path[:, 1], label='Polyak_CONRAD', marker='o', color='green',markersize=5)
#plt.plot(sgd_adapt_path[:, 0], sgd_adapt_path[:, 1], label='SGD_adapt', marker='o', color='orange',markersize=5)

# Set labels and legend
plt.xlabel('X')
plt.ylabel('Y')
#plt.title('Contour Plot with Various Optimization Paths')
plt.legend()

# Show the plot
plt.show()


# Generate a meshgrid for the contour plot
#x = np.linspace(-10, 10, 100)
#y = np.linspace(-10, 10, 100)
# For trig fn
x = np.linspace(-0.5, 4, 100)
y = np.linspace(0.5, 2.5, 100)
X, Y = np.meshgrid(x, y)
Z = convex_function(X, Y)

# Plot the contour plot of the convex function
#plt.figure(figsize=(8, 8))
plt.figure(figsize=(6, 5))
contour = plt.contour(X, Y, Z, levels=20, cmap='viridis')
plt.clabel(contour, inline=True, fontsize=8)

# Plot the optimization paths with distinct colors
#plt.plot(sgd_path[:, 0], sgd_path[:, 1], label='SGD', marker='o', color='orange',markersize=5)
plt.plot(3.14159,1.5708,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
#plt.plot(0,0,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
#plt.plot(central_gd_path[:, 0], central_gd_path[:, 1], label='centralGD', marker='o', color='orange',markersize=5)
#plt.plot(midpoint_path[:, 0], midpoint_path[:, 1], label='Midpoint', marker='o', color='cyan',markersize=5)
#plt.plot(theta_path[:, 0], theta_path[:, 1], label='theta', marker='o', color='black',markersize=5)
#plt.plot(adam_path[:, 0], adam_path[:, 1], label='Adam', marker='o', color='black',markersize=5)
plt.plot(nesterov_path[:, 0], nesterov_path[:, 1], label='Nesterov', marker='o', color='blue',markersize=5)
#plt.plot(momentum_path[:, 0], momentum_path[:, 1], label='Momentum', marker='o', color='navy',markersize=5)
#plt.plot(gd_path[:, 0], gd_path[:, 1], label='GD', marker='o', color='red',markersize=5)
plt.plot(nesterov_adapt_path[:, 0], nesterov_adapt_path[:, 1], label='Nesterov_CONRAD', marker='o', color='purple',markersize=5)
#plt.plot(momentum_adapt_path[:, 0], momentum_adapt_path[:, 1], label='Momentum_adapt', marker='o', color='green',markersize=5)
#plt.plot(sgd_adapt_path[:, 0], sgd_adapt_path[:, 1], label='SGD_adapt', marker='o', color='orange',markersize=5)

# Set labels and legend
plt.xlabel('X')
plt.ylabel('Y')
#plt.title('Contour Plot with Various Optimization Paths')
plt.legend()

# Show the plot
plt.show()