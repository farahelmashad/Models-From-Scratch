import numpy as np
import random

x= np.array([
    [1, 2, 3],
    [2, 3, 4],
    [3, 4, 5],
    [4, 5, 6],
    [5, 6, 7],
    [6, 7, 8],
    [7, 8, 9]
])
y = np.array([155,197,244,300,356,407,448])

def LinearRegression(x, y, x_train, trick='square', eta1=0.01, eta2=0.01, epochs=1000):
    n_features=x.shape[1]
    m = np.random.rand(n_features)
    b = random.random()
    

    for _ in range(epochs):
        m,b=gradient_descent(x,y,eta1,m,b)

    return float(np.dot(x_train, m) + b)


def simple(X,Y,eta1,eta2,m,b): 
    y_hat = np.dot(m, X) + b
    if Y > y_hat:
        m += eta1
        b += eta2
    else:
        m -= eta1
        b -= eta2
    return m, b

def square(X, Y, eta1, m, b):
    y_hat = np.dot(m, X) + b
    error = Y - y_hat
    m += eta1 * X * error
    b += eta1 * error
    return m, b


def absolute(X, Y, eta1, m, b):
    y_hat = np.dot(m, X) + b
    if Y > y_hat:
        m += eta1 * X
        b += eta1
    else:
        m -= eta1 * X
        b -= eta1
    return m, b

def gradient_descent(x,y,eta1,m,b):
    indices = np.arange(len(x))
    np.random.shuffle(indices)
    for idx in indices:
        X = x[idx]
        Y = y[idx]
        y_hat = np.dot(m, X) + b
        error=y_hat-Y
        m-=eta1*X*error
        b-=eta1*error

    return m,b

x_test=np.array([8,9,10])
print(LinearRegression(x,y,x_test))
