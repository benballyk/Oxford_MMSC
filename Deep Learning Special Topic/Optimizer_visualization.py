import numpy as np
import matplotlib.pyplot as plt

# Define the convex function
def convex_function(x, y):
    #return x**2 + 3*y**2 - 0.4*x*y
    return x**2 + y**2 + 1000*np.exp(-0.2*((x-5)**2+(y-4)**2))

# Define the gradients of the convex function
def gradient(x, y):
    #grad_x = 2 * x -0.4*y 
    #grad_y = 6 * y -0.4*x
    grad_x = 2 * x -0.04*1000*(x-5)*np.exp(-0.2*((x-5)**2+(y-4)**2)) 
    grad_y = 6 * y -0.04*1000*(y-5)*np.exp(-0.2*((x-5)**2+(y-4)**2)) 
    return np.array([grad_x, grad_y])

# Function to perform optimization using different optimizers
def optimize(optimizer, initial_position, learning_rate=0.05, momentum=0.8, iterations=15):
    position = initial_position
    velocity = np.zeros_like(position)
    t =0
    m_t = np.zeros_like(position)
    v_t = np.zeros_like(position)
    positions = [position]

    for k in range(iterations):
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
            position = position - learning_rate * grad
        elif optimizer=="Midpoint":
            # Compute gradient at the lookahead position
            lookahead_position = position + momentum * velocity
            grad = 0.5*gradient(lookahead_position[0], lookahead_position[1]) + 0.5*gradient(position[0], position[1])
            velocity = momentum * velocity - learning_rate * grad
            #velocity = 
            position = position + velocity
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
            #velocity = 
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
x = np.linspace(-10, 10, 100)
y = np.linspace(-10, 10, 100)
X, Y = np.meshgrid(x, y)
Z = convex_function(X, Y)

# Plot the contour plot of the convex function
plt.figure(figsize=(8, 8))
contour = plt.contour(X, Y, Z, levels=20, cmap='viridis')
plt.clabel(contour, inline=True, fontsize=8)

# Define initial position
#initial_position_gd = np.array([2.5, (2.75**0.5)])
#initial_position_m = np.array([2, -(5**0.5)])
#initial_position_n = np.array([1, 8**(0.5)])
initial_position = np.array([7, 9])


# Optimize using different optimizers with distinct colors
#gd_path = np.vstack([initial_position, optimize("GD", initial_position)])
gd_path = optimize("GD", initial_position)
momentum_path = optimize("Momentum", initial_position)
nesterov_path = optimize("Nesterov", initial_position)
midpoint_path = optimize("Midpoint", initial_position)
theta_path = optimize("Theta", initial_position)
adam_path = optimize("Adam", initial_position)

# Plot the optimization paths with distinct colors
plt.plot(-0.026,-0.0086,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
#plt.plot(0,0,label='Global Mimumum',marker='*',color='black',markersize=8,linestyle='None')
plt.plot(gd_path[:, 0], gd_path[:, 1], label='Vanilla Gradient Descent', marker='o', color='red',markersize=5)
plt.plot(momentum_path[:, 0], momentum_path[:, 1], label='Polyak Momentum', marker='o', color='green',markersize=5)
plt.plot(nesterov_path[:, 0], nesterov_path[:, 1], label='Nesterov Momentum', marker='o', color='blue',markersize=5)
#plt.plot(midpoint_path[:, 0], midpoint_path[:, 1], label='Midpoint Momentum', marker='o', color='cyan',markersize=5)
#plt.plot(theta_path[:, 0], theta_path[:, 1], label='theta', marker='o', color='black',markersize=5)
#plt.plot(adam_path[:, 0], adam_path[:, 1], label='Adam', marker='o', color='black',markersize=5)

# Set labels and legend
plt.xlabel('X')
plt.ylabel('Y')
plt.title('Optimization Paths on an Arbitrary 2-D Non-Convex Loss Landscape')
plt.legend()

# Show the plot
plt.show()
print(gd_path[-1,:])
