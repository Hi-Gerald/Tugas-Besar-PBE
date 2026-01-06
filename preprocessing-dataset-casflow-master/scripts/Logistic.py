import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import odeint

# === 1. Load cumulative data ===
data = pd.read_csv("../data/cumulative_Ct.csv")
t_data = data['t'].values.astype(float)
C_data = data['C'].values.astype(float)

# === 2. Logistic ODE definition ===
# dC/dt = r * C * (1 - C/K)
def logistic_ode(C, t, r, K):
    return r * C * (1 - C / K)

# === 3. Fit r and K by simple grid search (robust to short series)
# You can replace with more advanced optimization if needed.
C0 = max(C_data[0], 1e-6)
K_candidates = np.linspace(max(C_data)*1.05, max(C_data)*5.0, 50)
r_candidates = np.linspace(1e-3, 1.0, 100)

best_rmse = np.inf
best_params = (None, None)
best_curve = None

for K in K_candidates:
    for r in r_candidates:
        C_sol = odeint(logistic_ode, C0, t_data, args=(r, K)).ravel()
        rmse = np.sqrt(np.mean((C_sol - C_data)**2))
        if rmse < best_rmse and np.all(C_sol >= 0) and np.all(C_sol <= K*1.2):
            best_rmse = rmse
            best_params = (r, K)
            best_curve = C_sol

r_hat, K_hat = best_params
print(f"Logistic ODE fit: r={r_hat:.4f}, K={K_hat:.0f}, RMSE={best_rmse:.3f}")

# === 4. Forecast forward using the ODE ===
t_last = t_data[-1]
horizon = 24  # forecast 24 time units ahead
t_fore = np.arange(t_last, t_last + horizon + 1, t_data[1]-t_data[0] if len(t_data)>1 else 1.0)

# continue integration from last state
C_last = best_curve[-1]
t_all = np.concatenate([t_data, t_fore[1:]])
C_all = odeint(logistic_ode, C0, t_all, args=(r_hat, K_hat)).ravel()

# === 5. Plot ===
plt.figure(figsize=(9,5))
plt.plot(t_data, C_data, 'bo', label='Data')
plt.plot(t_data, best_curve, 'r-', label='Logistic ODE fit')
plt.plot(t_all, C_all, 'm--', alpha=0.8, label='Logistic ODE forecast')
plt.xlabel('t (time units)')
plt.ylabel('C(t) cumulative')
plt.title('Logistic model solved via ODE integration')
plt.legend()
plt.grid(True)
plt.show()
