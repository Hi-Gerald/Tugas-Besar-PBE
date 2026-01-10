import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.integrate import odeint

# === 1. Load data ===
data = pd.read_csv("../data/cumulative_Ct.csv")
t = data['t'].values
C = data['C'].values

# === 2. Logistic model ===
def logistic(t, K, r, C0):
    A = (K - C0) / C0
    return K / (1 + A * np.exp(-r * t))

# initial guess
p0 = [max(C), 0.1, C[0]]
params_logistic, _ = curve_fit(logistic, t, C, p0, maxfev=10000)
K, r, C0 = params_logistic
C_logistic = logistic(t, K, r, C0)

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
plt.plot(t, C_logistic, 'r-', label=f"Logistic fit (K={K:.0f}, r={r:.3f})")
plt.plot(t, C_sir, 'g--', label=f"SIR fit (β={beta:.4f}, γ={gamma:.3f})")
plt.xlabel("t (time units)")
plt.ylabel("C(t) cumulative")
plt.title("Cascade diffusion: Logistic vs SIR")
plt.legend()
plt.grid(True)
plt.show()

# === 5. Print parameters ===
print("Logistic parameters: K=%.0f, r=%.3f, C0=%.0f" % (K, r, C0))
print("SIR parameters: beta=%.4f, gamma=%.3f" % (beta, gamma))

# === 6. Hybrid model ===
alpha = 0.5  # bobot campuran (0.5 = rata-rata)
C_hybrid = alpha * C_logistic + (1 - alpha) * C_sir

# Plot comparison
plt.figure(figsize=(8,5))
plt.plot(t, C, 'bo', label="Data")
plt.plot(t, C_logistic, 'r-', alpha=0.7, label="Logistic fit")
plt.plot(t, C_sir, 'g--', alpha=0.7, label="SIR fit")
plt.plot(t, C_hybrid, 'm-', linewidth=2, label=f"Hybrid (α={alpha})")
plt.xlabel("t (time units)")
plt.ylabel("C(t) cumulative")
plt.title("Cascade diffusion: Hybrid Logistic–SIR")
plt.legend()
plt.grid(True)
plt.show()

# Error comparison
rmse_log = np.sqrt(np.mean((C - C_logistic)**2))
rmse_sir = np.sqrt(np.mean((C - C_sir)**2))
rmse_hybrid = np.sqrt(np.mean((C - C_hybrid)**2))

print("RMSE Logistic:", rmse_log)
print("RMSE SIR:", rmse_sir)
print("RMSE Hybrid:", rmse_hybrid)
