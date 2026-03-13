import numpy as np
from utils import load_data, map_feature, sig

def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters, lambda_):
    m = len(X)
    for i in range(num_iters):
        dj_db, dj_dw = gradient_function(X, y, w_in, b_in, lambda_)
        w_in = w_in - alpha * dj_dw
        b_in = b_in - alpha * dj_db
    return w_in, b_in

def compute_cost_logistic(X, y, w, b, lambda_=0):
    m = X.shape[0]
    cost = 0
    for i in range(m):
        z = np.dot(X[i], w) + b
        f_wb = sig(z)
        cost += -y[i]*np.log(f_wb) - (1-y[i])*np.log(1-f_wb)
    return cost / m

def compute_gradient_logistic(X, y, w, b, lambda_=0):
    m, n = X.shape
    dj_dw = np.zeros(w.shape)
    dj_db = 0.
    for i in range(m):
        f_wb = sig(np.dot(X[i], w) + b)
        err = f_wb - y[i]
        dj_db += err
        for j in range(n):
            dj_dw[j] += err * X[i, j]
    return dj_db/m, dj_dw/m

def compute_cost_reg(X, y, w, b, lambda_):
    cost = compute_cost_logistic(X, y, w, b)
    reg_cost = (lambda_/(2*len(X))) * np.sum(w**2)
    return cost + reg_cost

def compute_gradient_reg(X, y, w, b, lambda_):
    dj_db, dj_dw = compute_gradient_logistic(X, y, w, b)
    dj_dw += (lambda_/len(X)) * w
    return dj_db, dj_dw

# ---------- Admission ----------
X_admission, y_admission = load_data("ex2data1.txt")
m, n = X_admission.shape
np.random.seed(1)
initial_w = 0.01 * (np.random.rand(n).reshape(-1) - 0.5)
initial_b = -8.
iterations = 10000
alpha = 0.001
w_admission, b_admission = gradient_descent(
    X_admission, y_admission, initial_w, initial_b,
    compute_cost_logistic, compute_gradient_logistic,
    alpha, iterations, 0
)
np.save('w_admission.npy', w_admission)
np.save('b_admission.npy', b_admission)
print("✅ Modèle admission sauvegardé.")

# ---------- Microchips ----------
X_micro, y_micro = load_data("ex2data2.txt")
X_mapped = map_feature(X_micro[:, 0], X_micro[:, 1])
np.random.seed(1)
initial_w = np.random.rand(X_mapped.shape[1]) - 0.5
initial_b = 1.
lambda_ = 0.01
iterations = 10000
alpha = 0.01
w_micro, b_micro = gradient_descent(
    X_mapped, y_micro, initial_w, initial_b,
    compute_cost_reg, compute_gradient_reg,
    alpha, iterations, lambda_
)
np.save('w_microchips.npy', w_micro)
np.save('b_microchips.npy', b_micro)
print("✅ Modèle microchips sauvegardé.")
