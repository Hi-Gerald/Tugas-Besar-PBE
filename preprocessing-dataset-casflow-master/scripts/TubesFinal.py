import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.integrate import odeint

# === 1. Load data ===
data = pd.read_csv("../data/cumulative_Ct.csv")
t = data['t'].values.astype(float)
C = data['C'].values.astype(float)

# === 2. Logistic ODE model (numerical solution) ===
def logistic_ode(C, t, r, K):
    return r * C * (1 - C / K)

# initial condition
C0 = max(C[0], 1e-6)

# grid search for r and K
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

# === 3. SIR model ===
def SIR(y, t, beta, gamma, N):
    S, I, R = y
    dSdt = -beta * S * I / N
    dIdt = beta * S * I / N - gamma * I
    dRdt = gamma * I
    return dSdt, dIdt, dRdt

# total population approx
N = max(C) * 1.2  # asumsi populasi sedikit lebih besar dari cascade max
I0 = C[0]  # infected awal
R0 = 0
S0 = N - I0
y0 = S0, I0, R0

def solve_SIR(t, beta, gamma):
    sol = odeint(SIR, y0, t, args=(beta, gamma, N))
    S, I, R = sol.T
    return I + R  # cumulative infected

# fitting SIR
def fit_func(t, beta, gamma):
    return solve_SIR(t, beta, gamma)

p0 = [0.001, 0.1]
params_sir, _ = curve_fit(fit_func, t, C, p0, maxfev=10000)
beta, gamma = params_sir
C_sir = fit_func(t, beta, gamma)

# === 4. Plot comparison ===
plt.figure(figsize=(8,5))
plt.plot(t, C, 'bo', label="Data")
plt.plot(t, C_logistic, 'r-', label=f"Logistic ODE fit (K={K_hat:.0f}, r={r_hat:.3f})")
plt.plot(t, C_sir, 'g--', label=f"SIR fit (β={beta:.4f}, γ={gamma:.3f})")
plt.xlabel("t (time units)")
plt.ylabel("C(t) cumulative")
plt.title("Cascade diffusion: Logistic ODE vs SIR")
plt.legend()
plt.grid(True)
plt.show()

# === 5. Print parameters ===
print("Logistic ODE parameters: K=%.0f, r=%.3f, C0=%.0f" % (K_hat, r_hat, C0))
print("SIR parameters: beta=%.4f, gamma=%.3f" % (beta, gamma))

# Error comparison
rmse_log = np.sqrt(np.mean((C - C_logistic)**2))
rmse_sir = np.sqrt(np.mean((C - C_sir)**2))

print("RMSE Logistic ODE:", rmse_log)
print("RMSE SIR:", rmse_sir)
