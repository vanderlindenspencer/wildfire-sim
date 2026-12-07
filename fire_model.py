import random
import numpy as np

# Cell states
EMPTY = 0
UNBURNED = 1
BURNING = 2
BURNED = 3

DX = 10.0
DT = 1.0
BURN_TIME = 10.0

# Temperatures
T_AMBIENT = 20.0
T_IGNITION = 300.0
T_FIRE = 800.0

# Heat model
ALPHA_AIR = 2.2e-5
ALPHA_EFF = 0.188
Q_FIRE = 10.0
HEAT_DT = DT * 60.0
N_SUBSTEPS = 2
SUB_DT = HEAT_DT / N_SUBSTEPS

P_MAX = 1.0
COOLING_TIME = 600.0

# Environmental parameters
WIND_FACTOR = 0.01
MOISTURE_T_RISE = 300.0


def make_forest(nx, ny, density):
    """Make a forest with the requested fraction of tree cells."""
    grid = np.zeros((ny, nx), dtype=int)
    n_trees = round(density * nx * ny)
    chosen = random.sample(range(nx * ny), n_trees)

    for k in chosen:
        grid[k // nx, k % nx] = UNBURNED

    return grid


def ignition_probability(T, T_ign=T_IGNITION):
    """Probability that an unburned tree ignites during one model step."""
    frac = (T - T_AMBIENT) / (T_ign - T_AMBIENT)
    frac = min(max(frac, 0.0), 1.0)
    return P_MAX * frac


def wind_components(wind_speed, wind_dir):
    """Return heat-transport velocity (vx, vy), with positive vy pointing up."""
    u = WIND_FACTOR * wind_speed
    angle = np.radians(wind_dir)
    return u * np.cos(angle), u * np.sin(angle)


def moisture_shift(moisture):
    """Increase the ignition-temperature threshold as moisture increases."""
    return MOISTURE_T_RISE * moisture


def heat_substeps(alpha, dt, dx, vx, vy):
    """Choose enough substeps to satisfy the model's explicit stability limit."""
    stability = 4 * alpha * dt / dx**2 + (abs(vx) + abs(vy)) * dt / dx
    return max(N_SUBSTEPS, int(np.ceil(stability / 0.9)))


def heat_step_wind(T, source, alpha, dt, dx, vx, vy, Q=0.0, T_cap=None):
    """One Forward Euler step of the 2D heat equation with wind advection."""
    T_new = T.copy()
    C = T[1:-1, 1:-1]

    d2x = (T[1:-1, :-2] - 2*C + T[1:-1, 2:]) / dx**2
    d2y = (T[:-2, 1:-1] - 2*C + T[2:, 1:-1]) / dx**2

    # Convert vertical velocity to array-row coordinates (rows increase down).
    vy = -vy

    if vx >= 0:
        dTdx = (C - T[1:-1, :-2]) / dx
    else:
        dTdx = (T[1:-1, 2:] - C) / dx

    if vy >= 0:
        dTdy = (C - T[:-2, 1:-1]) / dx
    else:
        dTdy = (T[2:, 1:-1] - C) / dx

    T_new[1:-1, 1:-1] = (
        C + alpha * dt * (d2x + d2y)
        - dt * (vx * dTdx + vy * dTdy)
    )

    if source is not None:
        T_new[source] += Q * dt
        if T_cap is not None:
            T_new[source] = np.minimum(T_new[source], T_cap)

    return T_new


def step_env(grid, burn_timer, T, moisture=0.0, wind_speed=0.0, wind_dir=0.0):
    """Advance the coupled fire, heat, wind, and moisture model by one minute."""
    ny, nx = grid.shape
    new_grid = grid.copy()

    vx, vy = wind_components(wind_speed, wind_dir)
    shift = moisture_shift(moisture)

    source = (grid == BURNING)
    n_sub = heat_substeps(ALPHA_EFF, HEAT_DT, DX, vx, vy)

    for k in range(n_sub):
        T = heat_step_wind(
            T, source, ALPHA_EFF, HEAT_DT / n_sub, DX,
            vx, vy, Q_FIRE, T_FIRE
        )

    burned = (grid == BURNED)
    T[burned] = (
        T_AMBIENT
        + (T[burned] - T_AMBIENT) * np.exp(-HEAT_DT / COOLING_TIME)
    )

    for y in range(ny):
        for x in range(nx):
            if grid[y, x] == BURNING:
                burn_timer[y, x] += DT
                if burn_timer[y, x] >= BURN_TIME:
                    new_grid[y, x] = BURNED

            elif grid[y, x] == UNBURNED:
                p = ignition_probability(T[y, x] - shift)
                if p > 0 and random.random() < p:
                    new_grid[y, x] = BURNING

    return new_grid, burn_timer, T


def run_fire_env(
    grid, moisture=0.0, wind_speed=0.0, wind_dir=0.0,
    max_time=600.0, keep_snapshots=True
):
    """Run until the fire goes out or max_time is reached."""
    burn_timer = np.zeros(grid.shape)
    T = np.full(grid.shape, T_AMBIENT)
    t = 0.0

    snapshots = [(t, grid.copy(), T.copy())]
    history = []

    while t < max_time and np.any(grid == BURNING):
        grid, burn_timer, T = step_env(
            grid, burn_timer, T, moisture, wind_speed, wind_dir
        )
        t += DT

        if keep_snapshots:
            snapshots.append((t, grid.copy(), T.copy()))

        history.append((
            t,
            np.count_nonzero(grid == BURNING),
            np.count_nonzero(grid == BURNED)
        ))

    if not keep_snapshots:
        snapshots = [(t, grid.copy(), T.copy())]

    return snapshots, history
