import numpy as np
from scipy.integrate import odeint
import matplotlib.pyplot as plt

# -----------------------------
# Parameter Sistem
# -----------------------------
rho = 998.0       # massa jenis air (kg/m^3)
A = 0.8           # luas penampang tangki (m^2)
c = 40.0          # konstanta aliran masuk (kg/s per %)
t = np.linspace(0, 12, 121)   # waktu simulasi 0–12 s, step 0.1 s

# -----------------------------
# Profil intensitas hujan (u)
# -----------------------------
# u(t) = 80% dari t=3 sampai t<8 detik
# Gunakan tanda "< 8.0" agar hujan berhenti tepat di 8 detik,
# sesuai dengan perhitungan manual (durasi 5 detik).
u_values = np.zeros_like(t)
u_values[(t >= 3.0) & (t < 8.0)] = 80.0

# Fungsi interpolasi untuk mendapatkan u pada waktu tertentu
def u_of_time(time, t_grid, u_grid):
    return np.interp(time, t_grid, u_grid)

# -----------------------------
# Model sistem (Persamaan ODE)
# -----------------------------
# dh/dt = (c / (rho * A)) * u(t)
const_factor = c / (rho * A)  # konstanta utama
def dhdt(h, time):
    u_now = u_of_time(time, t, u_values)
    return const_factor * u_now

# Simulasi dengan odeint

h0 = 0.0  # kondisi awal: tinggi awal 0 m
h = odeint(dhdt, h0, t).flatten()

# Solusi analitik (pembanding)

h_analytic = np.zeros_like(t)
for i, ti in enumerate(t):
    if ti < 3.0:
        h_analytic[i] = 0.0
    elif ti < 8.0:
        h_analytic[i] = const_factor * 80.0 * (ti - 3.0)
    else:
        h_analytic[i] = const_factor * 80.0 * (8.0 - 3.0)

# Perbandingan hasil

h_at_8_numeric = float(np.interp(8.0, t, h))
h_at_8_analytic = const_factor * 80.0 * (8.0 - 3.0)

print("===================================================")
print("HASIL SIMULASI TANGKI PENAMPUNGAN AIR HUJAN")
print("---------------------------------------------------")
print(f"Konstanta c/(rho*A) = {const_factor:.10f} m/(s·%)")
print(f"Ketinggian pada t=8s (hasil numerik)  = {h_at_8_numeric:.8f} m")
print(f"Ketinggian pada t=8s (hasil analitik) = {h_at_8_analytic:.8f} m")
print("===================================================")

# Plot hasil simulasi

plt.figure(figsize=(8,4))
plt.plot(t, h, label='h(t) numerik', color='blue')
plt.plot(t, h_analytic, '--', label='h(t) analitik', color='red')
plt.xlabel('Waktu (s)')
plt.ylabel('Ketinggian air h(t) (m)')
plt.title('Simulasi Tangki Penampungan Air Hujan')
plt.legend(frameon=False)
plt.grid(True)

plt.figure(figsize=(8,2.5))
plt.plot(t, u_values, color='green', label='u(t) - intensitas hujan (%)')
plt.ylim(-5, 100)
plt.xlabel('Waktu (s)')
plt.ylabel('u(t) (%)')
plt.title('Profil Intensitas Hujan (Step Input)')
plt.grid(True)
plt.legend(frameon=False)

plt.show()
