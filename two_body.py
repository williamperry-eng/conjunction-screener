import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

MU = 398600.4418  # km^3/s^2

def two_body(t, state):
    r = state[:3]
    v = state[3:]
    a = -MU * r / np.linalg.norm(r)**3
    return np.concatenate((v,a))

r0 = np.array([6928.0, 0.0, 0.0])
v0 = np.array([0.0, np.sqrt(MU / 6928.0), 0.0])

state0 = np.concatenate((r0,v0)) #starting [x,y,z,vx,vy,vz]

a_orbit = np.linalg.norm(r0) #circular orbit: semi-major axis = |r0|
T = 2*np.pi*np.sqrt(a_orbit**3 / MU) #orbital period in seconds

t_eval = np.linspace(0,T,1000) #1000 evenly spaced times to record
sol = solve_ivp(two_body, (0,T), state0, t_eval=t_eval, rtol = 1e-10, atol=1e-10)

print(sol.status, sol.y.shape)
print("Period:", T/60, "minutes")

x = sol.y[0]
y = sol.y[1]

plt.plot(x,y, label="orbit")
plt.plot(0,0, "o", label ="Earth center")
plt.axis("equal")
plt.xlabel("x [km]"); plt.ylabel("y  [km]")
plt.legend(loc="upper right"); plt.title("Two-body orbit, 550 km")
r_mag = np.linalg.norm(sol.y[:3], axis=0) #|r| at every time step
v_mag = np.linalg.norm(sol.y[3:], axis=0) #|v| at every time step
energy = v_mag**2 / 2 -MU/r_mag #specific orbital energy

print("Radius variation [m]:", (r_mag.max() - r_mag.min()) * 1000)
print("Energy drift:", np.abs(energy-energy[0]).max())
plt.savefig("orbit.png", dpi=150)
plt.show()
