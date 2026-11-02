import numpy

# 1D ----------
def logistic_map(x0=0.354123, r=3.9999, warm_up=1000):
    # x_{n+1} = r * x_n * (1 - x_n)
    assert 0.0 < x0 < 1.0, "x0 deve essere compreso tra 0 e 1"
    assert 3.57 < r <= 4.0, "r deve essere in regime caotico"
    x = x0
    # Warm-up
    for _ in range(warm_up):
        x = r * x * (1.0 - x)
    sbox = []
    # Rejection sampling
    while len(sbox) < 256:
        x = r * x * (1.0 - x)
        val = int(x * 1e8) % 256
        if val not in sbox:
            sbox.append(val)
    return sbox
    
def tent_map(x0=0.412356, mu=1.9999, warm_up=1000):
    # x_{n+1} = mu * x_n se x_n < 0.5 altrimenti mu * (1 - x_n)
    assert 0.0 < x0 < 1.0, "x0 deve essere compreso tra 0 e 1"
    assert 1.0 < mu <= 2.0, "mu deve essere in (1, 2]"
    x = x0
    # Warm-up
    for _ in range(warm_up):
        x = (mu * x) if x < 0.5 else (mu * (1.0 - x))
    sbox = []
    # Rejection sampling
    while len(sbox) < 256:
        if x < 0.5:
            x = mu * x
        else:
            x = mu * (1.0 - x)
        val = int(x * 1e8) % 256
        if val not in sbox:
            sbox.append(val)
    return sbox

def sine_map(mu: float = 4.0, x0: float = 0.35) -> list:
    # x_{n+1} = (mu / 4) * sin(pi * x_n)
    x = x0
    N = 256
    for _ in range(500):
        x = (mu / 4.0) * numpy.sin(numpy.pi * x)        
    sbox_set = set()
    sbox = []    
    while len(sbox) < N:
        x = (mu / 4.0) * numpy.sin(numpy.pi * x)
        val = int(numpy.floor(x * 1e6)) % N
        if val not in sbox_set:
            sbox_set.add(val)
            sbox.append(val)            
    return sbox

def chebyshev_map(x0=0.4321, k=4, warm_up=1000):
    # x_{n+1} = cos(k * arccos(x_n)) su intervallo (-1, 1)
    assert -1.0 < x0 < 1.0 and x0 != 0.0, "x0 deve essere in (-1, 1) non nullo"
    assert k >= 2, "Il grado k deve essere >= 2"
    x = x0
    for _ in range(warm_up):
        x = numpy.cos(k * numpy.arccos(numpy.clip(x, -1.0, 1.0)))
    sbox = []
    while len(sbox) < 256:
        x = numpy.cos(k * numpy.arccos(numpy.clip(x, -1.0, 1.0)))
        # Scala da (-1, 1) a (0, 1) prima di discretizzare
        norm_val = (x + 1.0) / 2.0
        val = int(norm_val * 1e8) % 256
        if val not in sbox:
            sbox.append(val)
    return sbox

# 2D ----------
def arnold_cat_map(p=3, q=5, iterations=10):
    # [x'; y'] = [[1, p], [q, p*q + 1]] * [x; y] mod 16
    # Biiettiva per costruzione algebrica su GL(2, Z_16)
    n = 16  # 16 x 16 = 256 celle
    grid = numpy.arange(256, dtype=int).reshape((n, n))
    for _ in range(iterations):
        new_grid = numpy.empty_like(grid)
        for x in range(n):
            for y in range(n):
                nx = (x + p * y) % n
                ny = (q * x + (p * q + 1) * y) % n
                new_grid[nx, ny] = grid[x, y]
        grid = new_grid
    return grid.flatten().tolist()

def standard_map(K: float = 3.5, p0: float = 0.2, x0: float = 0.7) -> list:
    # p_{n+1} = (p_n + K * sin(x_n)) mod 2*pi
    # x_{n+1} = (x_n + p_{n+1}) mod 2*pi
    N = 256
    warmup = 500
    p = p0
    x = x0
    two_pi = 2.0 * numpy.pi
    for _ in range(warmup):
        p = (p + K * numpy.sin(x)) % two_pi
        x = (x + p) % two_pi        
    sbox_set = set()
    sbox = []    
    while len(sbox) < N:
        p = (p + K * numpy.sin(x)) % two_pi
        x = (x + p) % two_pi
        # estrazione byte
        val = int(numpy.floor((x / two_pi) * 1e6)) % N
        if val not in sbox_set:
            sbox_set.add(val)
            sbox.append(val)            
    return sbox

def henon_map(a: float = 1.4, b: float = 0.3, x0: float = 0.1, y0: float = 0.1) -> list:
    # x_{n+1} = 1 - a * x_n^2 + y_n
    # y_{n+1} = b * x_n
    x, y = x0, y0
    N = 256
    for _ in range(1000):
        x_next = 1.0 - a * (x**2) + y
        y = b * x
        x = x_next        
    sbox_set = set()
    sbox = []    
    while len(sbox) < N:
        x_next = 1.0 - a * (x**2) + y
        y = b * x
        x = x_next
        # mappatura
        val = int(numpy.floor(abs(x * 1e5))) % N
        if val not in sbox_set:
            sbox_set.add(val)
            sbox.append(val)            
    return sbox

# 3D ----------
def lorenz_system(x0=1.0, y0=1.0, z0=1.0, sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.01, warm_up=1000):
    # dx/dt = sigma*(y - x)
    # dy/dt = x*(rho - z) - y
    # dz/dt = x*y - beta*z
    def derivatives(state):
        x, y, z = state
        dx = sigma * (y - x)
        dy = x * (rho - z) - y
        dz = x * y - beta * z
        return numpy.array([dx, dy, dz])
    def rk4_step(state, dt):
        k1 = derivatives(state)
        k2 = derivatives(state + 0.5 * dt * k1)
        k3 = derivatives(state + 0.5 * dt * k2)
        k4 = derivatives(state + dt * k3)
        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    state = numpy.array([x0, y0, z0], dtype=numpy.float64)
    # Warm-up
    for _ in range(warm_up):
        state = rk4_step(state, dt)
    sbox = []
    while len(sbox) < 256:
        state = rk4_step(state, dt)
        val = int(abs(state[0]) * 1e6) % 256
        if val not in sbox:
            sbox.append(val)
    return sbox

def chen_system(x0=-0.1, y0=0.5, z0=-0.6, a=35.0, b=3.0, c=28.0, dt=0.005, warm_up=1000):
    # dx/dt = a*(y - x)
    # dy/dt = (c - a)*x - x*z + c*y
    # dz/dt = x*y - b*z
    def derivatives(state):
        x, y, z = state
        dx = a * (y - x)
        dy = (c - a) * x - x * z + c * y
        dz = x * y - b * z
        return numpy.array([dx, dy, dz])
    def rk4_step(state, dt):
        k1 = derivatives(state)
        k2 = derivatives(state + 0.5 * dt * k1)
        k3 = derivatives(state + 0.5 * dt * k2)
        k4 = derivatives(state + dt * k3)
        return state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    state = numpy.array([x0, y0, z0], dtype=numpy.float64)
    # Warm-up
    for _ in range(warm_up):
        state = rk4_step(state, dt)
    sbox = []
    while len(sbox) < 256:
        state = rk4_step(state, dt)
        val = int(abs(state[0]) * 1e6) % 256
        if val not in sbox:
          sbox.append(val)
    return sbox
    
def rossler_system(a: float = 0.2, b: float = 0.2, c: float = 5.7, dt: float = 0.01) -> list:
    # dx/dt = -y - z
    # dy/dt = x + a*y
    # dz/dt = b + z*(x - c)
    def deriv(state):
        x, y, z = state
        dx = -y - z
        dy = x + a * y
        dz = b + z * (x - c)
        return numpy.array([dx, dy, dz])
    state = numpy.array([0.1, 0.1, 0.1], dtype=numpy.float64)  
    for _ in range(2000):
        k1 = deriv(state)
        k2 = deriv(state + 0.5 * dt * k1)
        k3 = deriv(state + 0.5 * dt * k2)
        k4 = deriv(state + dt * k3)
        state += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    sbox_set = set()
    sbox = []
    N = 256    
    while len(sbox) < N:
        k1 = deriv(state)
        k2 = deriv(state + 0.5 * dt * k1)
        k3 = deriv(state + 0.5 * dt * k2)
        k4 = deriv(state + dt * k3)
        state += (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)        
        # campionamento
        val = int(numpy.floor(abs(state[0] + state[1] + state[2]) * 1000.0)) % N
        if val not in sbox_set:
            sbox_set.add(val)
            sbox.append(val)            
    return sbox


"""
fonti:
Logistic Map
    Robert M. May, "Simple mathematical models with very complicated dynamics"
Tent Map
    A. Lasota, M. C. Mackey, "Chaos, Fractals, and Noise: Stochastic Aspects of Dynamics" --
Chebyshev Map
    L. Kocarev et al., "Chebyshev maps and chaos-based cryptography" --
Sine Map
    H. G. Schuster, "Deterministic Chaos: An Introduction" --
Arnold Cat Map
    V. I. Arnold, A. Avez, "Ergodic Problems of Classical Mechanics"
Standard Map
    B. V. Chirikov, "A universal instability of many-dimensional oscillator systems"
Hénon Map
    Michel Hénon, "A two-dimensional mapping with a strange attractor"
Lorenz System
    Edward N. Lorenz, "Deterministic Nonperiodic Flow"
Chen System
    G. Chen, T. Ueta, "Yet another chaotic attractor"
Rössler System
    Otto E. Rössler, "An Equation for Continuous Chaos"
"""