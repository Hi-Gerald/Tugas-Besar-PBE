import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint
from scipy.optimize import curve_fit

# === 1. Load data ===
data = pd.read_csv("../data/cumulative_Ct.csv")
t = data['t'].values.astype(float)
C = data['C'].values.astype(float)

# === 2. Logistic ODE model ===
def logistic_ode(C, t, r, K):
    return r * C * (1 - C / K)

C0 = max(C[0], 1e-6)
K_candidates = np.linspace(max(C)*1.05, max(C)*5.0, 50)
r_candidates = np.linspace(1e-3, 1.0, 100)

best_rmse = np.inf
best_params = (None, None)
best_curve = None

for K in K_candidates:
    for r in r_candidates:
        C_sol = odeint(logistic_ode, C0, t, args=(r, K)).ravel()
        rmse = np.sqrt(np.mean((C_sol - C)**2))
        if rmse < best_rmse and np.all(C_sol >= 0) and np.all(C_sol <= K*1.2):
            best_rmse = rmse
            best_params = (r, K)
            best_curve = C_sol

r_hat, K_hat = best_params
C_logistic = best_curve

# Forecast horizon until ~95% of K
t_last = t[-1]
dt = t[1] - t[0] if len(t) > 1 else 1.0
t_fore = [t_last]
C_fore = [C_logistic[-1]]
while C_fore[-1] < 0.95 * K_hat:
    t_next = t_fore[-1] + dt
    C_next = odeint(logistic_ode, C_fore[-1], [t_fore[-1], t_next], args=(r_hat, K_hat)).ravel()[-1]
    t_fore.append(t_next)
    C_fore.append(C_next)

# === 3. SIR model ===
def SIR(y, t, beta, gamma, N):
    S, I, R = y
    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I
    return dSdt, dIdt, dRdt

N = max(C) * 1.2
I0 = C[0]
R0 = 0
S0 = N - I0
y0 = S0, I0, R0

def solve_SIR(t, beta, gamma):
    sol = odeint(SIR, y0, t, args=(beta, gamma, N))
    S, I, R = sol.T
    return I + R

def fit_func(t, beta, gamma):
    return solve_SIR(t, beta, gamma)

p0 = [0.001, 0.1]
params_sir, _ = curve_fit(fit_func, t, C, p0, maxfev=10000)
beta, gamma = params_sir
C_sir = fit_func(t, beta, gamma)

# === 4. Plot Logistic ODE ===
plt.figure(figsize=(8,5))
plt.plot(t, C, 'bo', label="Data")
plt.plot(t, C_logistic, 'r-', label="Logistic ODE fit")
plt.plot(t_fore, C_fore, 'm--', label="Forecast until 95% K")
plt.xlabel("t (time units)")
plt.ylabel("C(t) cumulative")
plt.title("Logistic ODE model with forecast")
plt.legend()
plt.grid(True)
plt.show()

# === 5. Plot SIR ===
plt.figure(figsize=(8,5))
plt.plot(t, C, 'bo', label="Data")
plt.plot(t, C_sir, 'g--', label="SIR fit")
plt.xlabel("t (time units)")
plt.ylabel("C(t) cumulative")
plt.title("SIR model fit")
plt.legend()
plt.grid(True)
plt.show()

# === 6. Plot Comparison ===
plt.figure(figsize=(8,5))
plt.plot(t, C, 'bo', label="Data")
plt.plot(t, C_logistic, 'r-', label="Logistic ODE fit")
plt.plot(t_sir, C_sir, 'g--', label="SIR fit")
plt.xlabel("t (time units)")
plt.ylabel("C(t) cumulative")
plt.title("Comparison: Logistic ODE vs SIR")
plt.legend()
plt.grid(True)
plt.show()

# === 7. Print parameters & RMSE ===
print(f"Logistic ODE parameters: K={K_hat:.0f}, r={r_hat:.3f}, C0={C0:.0f}")
print(f"SIR parameters: beta={beta:.4f}, gamma={gamma:.3f}")
print("RMSE Logistic ODE:", np.sqrt(np.mean((C - C_logistic)**2)))
print("RMSE SIR:", np.sqrt(np.mean((C - C_sir)**2)))
