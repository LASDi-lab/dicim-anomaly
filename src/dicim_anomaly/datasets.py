"""A synthetic machine for trying the library out and for tests.

Each row is one cycle of a machine. The settings (program, temperature, load, speed)
determine the expected energy, cycle time and peak torque; every machine adds a small
individual offset and every cycle some noise. Faulty cycles get a known deviation, and
the ``injected_fault`` column says which (``none``, ``energy``, ``time`` or ``torque``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

PROGRAMS = {"cotton": 150.0, "synthetics": 110.0, "eco": 200.0, "quick": 45.0}
TEMPERATURES = (20, 40, 60, 90)
FAULTS = ("energy", "time", "torque")


def make_synthetic(
    n_machines: int = 60,
    cycles_per_machine: int = 150,
    fault_share: float = 0.0,
    seed: int = 0,
    machine_prefix: str = "M",
) -> pd.DataFrame:
    """Return a table of cycles; ``fault_share`` of the cycles carry an injected fault."""
    rng = np.random.default_rng(seed)
    n = n_machines * cycles_per_machine
    machine = np.repeat([f"{machine_prefix}{i:04d}" for i in range(n_machines)], cycles_per_machine)
    machine_energy = np.repeat(rng.normal(1.0, 0.02, n_machines), cycles_per_machine)
    machine_torque = np.repeat(rng.normal(0.0, 0.1, n_machines), cycles_per_machine)

    program = rng.choice(list(PROGRAMS), size=n, p=[0.4, 0.25, 0.2, 0.15])
    temperature = rng.choice(TEMPERATURES, size=n, p=[0.15, 0.45, 0.3, 0.1])
    temperature = np.where(program == "quick", np.minimum(temperature, 40), temperature)
    load_kg = np.round(rng.uniform(1.0, 8.0, size=n), 1)
    speed_rpm = rng.choice([800, 1000, 1200, 1400], size=n)

    minutes = np.array([PROGRAMS[p] for p in program])
    water_l = 8.0 + 3.0 * load_kg
    heating_wh = np.maximum(temperature - 15, 0) * water_l * 1.16
    motor_wh = 0.002 * speed_rpm * (1 + 0.1 * load_kg) * minutes / 10
    energy_wh = (heating_wh + motor_wh + 30.0) * machine_energy * rng.normal(1.0, 0.04, n)
    duration_s = (minutes * 60 + (temperature - 20) * 12 + load_kg * 20) * rng.normal(1.0, 0.02, n)
    torque_nm = 0.6 * load_kg + 0.0015 * speed_rpm + machine_torque + rng.normal(0.0, 0.15, n)

    fault = np.full(n, "none", dtype=object)
    if fault_share > 0:
        faulty = rng.random(n) < fault_share
        fault[faulty] = rng.choice(FAULTS, size=int(faulty.sum()))
    energy_wh = np.where(fault == "energy", energy_wh * 1.35, energy_wh)
    duration_s = np.where(fault == "time", duration_s * 1.25, duration_s)
    torque_nm = np.where(fault == "torque", torque_nm + 1.5, torque_nm)

    return pd.DataFrame(
        {
            "machine_id": machine,
            "program": program,
            "temperature": temperature.astype(int),
            "load_kg": load_kg,
            "speed_rpm": speed_rpm.astype(int),
            "energy_wh": np.round(energy_wh, 1),
            "duration_s": np.round(duration_s, 0),
            "torque_max_nm": np.round(torque_nm, 3),
            "injected_fault": fault,
        }
    )
