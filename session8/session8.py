import numpy as np
import matplotlib.pyplot as plt

# Q1 - numerical gradient
def compute_gradient(f, x, h=1e-5):
    return (f(x + h) - f(x - h)) / (2 * h)

f = lambda x: x**2
print("Gradient of x^2 at x=3:", compute_gradient(f, 3))


# Q2 - partial derivatives
def partial_x(x, y, h=1e-5):
    return ((x+h)**2 + y**2 - ((x-h)**2 + y**2)) / (2*h)

def partial_y(x, y, h=1e-5):
    return (x**2 + (y+h)**2 - (x**2 + (y-h)**2)) / (2*h)

print("df/dx at (3,4):", partial_x(3, 4))
print("df/dy at (3,4):", partial_y(3, 4))


# Q3 - one gradient descent step
w = 0
lr = 0.1
grad = 2 * (w - 5)   # derivative of (w-5)^2
w_new = w - lr * grad
print("Updated w:", w_new)


# Q4 - learning rate comparison
def f4(x):
    return (x - 3) ** 2

def grad_f4(x):
    return 2 * (x - 3)

plt.figure()
for lr in [0.01, 0.1, 0.5]:
    x = 0
    vals = [x]
    for i in range(20):
        x = x - lr * grad_f4(x)
        vals.append(x)
    plt.plot(vals, label=f"lr={lr}")

plt.xlabel("iteration")
plt.ylabel("x value")
plt.legend()
plt.title("Gradient Descent Convergence")
plt.savefig("gd_convergence.png")
plt.show()


# Q5 - local vs global minima
x5 = np.linspace(-2, 4, 200)
y5 = x5**4 - 3*x5**3 + 2

plt.figure()
plt.plot(x5, y5)
plt.title("f(x) = x^4 - 3x^3 + 2")
plt.xlabel("x")
plt.ylabel("f(x)")
plt.savefig("minima_plot.png")
plt.show()
# from the graph: local min is near x=0, global min is near x=2.25
