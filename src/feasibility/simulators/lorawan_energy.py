"""
SimPy Discrete-Event Simulator: Tier 1 LoRaWAN Sensor Node Battery & Duty-Cycle.

Evaluates Theorem 1 (Energy & Duty-Cycle Inequality) and Corollary 1
(Bit-Energy Efficiency Inversion) on resource-constrained ARM Cortex-M0+
class microcontroller with Semtech SX1276 transceiver.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import simpy

from feasibility.theory import (
    lorawan_time_on_air,
    lorawan_bit_energy_efficiency,
    lorawan_bit_efficiency_inversion_threshold,
    lorawan_max_mac_operations,
    E_MAC_DEFAULT,
    E_GRAD_DEFAULT,
)

# Standard Case Study A Parameters (Datasheet Grounded)
DEFAULT_BATTERY_JOULES = 25920.0   # 2400 mAh @ 3.0V Li-SOCl2 (2.4 * 3600 * 3.0)
DEFAULT_P_SLEEP_W = 15e-6          # 5 uA @ 3.0V deep sleep
DEFAULT_P_TX_W = 0.36              # 120 mA @ 3.0V, +14 dBm PA_BOOST
DEFAULT_P_RX_W = 0.033             # 11 mA @ 3.0V RX mode
DEFAULT_T_RX_S = 0.15              # 150 ms combined RX1/RX2 windows
DEFAULT_T_WAKE_S = 3600.0          # 1 hour reporting interval
DEFAULT_BW_HZ = 125000.0           # 125 kHz bandwidth
DEFAULT_PAYLOAD_BYTES = 32         # 32-byte IoT telemetry packet
MCU_CLOCK_HZ = 48e6                # 48 MHz ARM Cortex-M0+


@dataclass
class LoRaWANSimResult:
    scheme: str
    sf: int
    n_mac: int
    t_wake_s: float
    toa_s: float
    duty_cycle_pct: float
    duty_cycle_compliant: bool
    e_comm_j: float
    e_comp_j: float
    e_sleep_j: float
    e_cycle_j: float
    rho_E: float
    pdr: float
    lifespan_years: float
    eta_mj_per_bit: float
    efficiency_inverted: bool


def run_lorawan_simulation(
    scheme: str = "neural_adr",
    sf: int = 7,
    n_mac: int = 100000,
    n_update: int = 0,
    t_wake_s: float = DEFAULT_T_WAKE_S,
    battery_joules: float = DEFAULT_BATTERY_JOULES,
    p_sleep_w: float = DEFAULT_P_SLEEP_W,
    p_tx_w: float = DEFAULT_P_TX_W,
    p_rx_w: float = DEFAULT_P_RX_W,
    t_rx_s: float = DEFAULT_T_RX_S,
    e_mac_j: float = E_MAC_DEFAULT,
    e_grad_j: float = E_GRAD_DEFAULT,
    bw_hz: float = DEFAULT_BW_HZ,
    payload_bytes: int = DEFAULT_PAYLOAD_BYTES,
    num_cycles: int = 200,
    seed: int = 42,
) -> LoRaWANSimResult:
    """
    Run SimPy discrete-event simulation of LoRaWAN end-device state machine:
    States: Deep Sleep -> Neural Inference -> RF TX Window -> RX1/RX2 Windows.
    """
    rng = np.random.default_rng(seed)
    env = simpy.Environment()

    toa_s = lorawan_time_on_air(sf=sf, bw_hz=bw_hz, payload_bytes=payload_bytes)
    t_active_rf = toa_s + t_rx_s
    t_comp_s = (n_mac / MCU_CLOCK_HZ) if scheme == "neural_adr" else 0.0

    # Regional 1% duty cycle check (ETSI EN 300 220-1)
    duty_cycle_frac = toa_s / t_wake_s
    duty_cycle_compliant = duty_cycle_frac <= 0.01

    # Base PDR for Classical Table-Lookup ADR vs On-Node Neural ADR
    # Channel condition modeled with slight advantage to Neural ADR (+5% PDR)
    pdr_base = 0.910
    delta_pdr = 0.050 if scheme == "neural_adr" else 0.0
    pdr = min(1.0, pdr_base + delta_pdr)

    # Energy tracking accumulators
    energy_comm_total = 0.0
    energy_comp_total = 0.0
    energy_sleep_total = 0.0
    cycles_completed = 0

    def device_process():
        nonlocal energy_comm_total, energy_comp_total, energy_sleep_total, cycles_completed
        for _ in range(num_cycles):
            # 1. CPU Inference Phase (if Neural ADR)
            if scheme == "neural_adr" and n_mac > 0:
                yield env.timeout(t_comp_s)
                e_comp = (n_mac * e_mac_j) + (n_update * e_grad_j)
                energy_comp_total += e_comp

            # 2. RF Transmission Window
            yield env.timeout(toa_s)
            e_tx = p_tx_w * toa_s
            energy_comm_total += e_tx

            # 3. Receive Windows (RX1 + RX2)
            yield env.timeout(t_rx_s)
            e_rx = p_rx_w * t_rx_s
            energy_comm_total += e_rx

            # 4. Deep Sleep Phase
            # Add stochastic sleep jitter (+/- 2%)
            actual_wake_period = rng.uniform(0.98 * t_wake_s, 1.02 * t_wake_s)
            t_sleep = max(0.0, actual_wake_period - (t_active_rf + t_comp_s))
            yield env.timeout(t_sleep)
            e_sleep = p_sleep_w * t_sleep
            energy_sleep_total += e_sleep

            cycles_completed += 1

    env.process(device_process())
    env.run()

    e_comm_avg = energy_comm_total / cycles_completed
    e_comp_avg = energy_comp_total / cycles_completed
    e_sleep_avg = energy_sleep_total / cycles_completed
    e_cycle_avg = e_comm_avg + e_comp_avg + e_sleep_avg

    rho_E = e_comp_avg / e_comm_avg if e_comm_avg > 0 else 0.0

    # Lifespan in years: C_batt / (E_cycle * cycles_per_year)
    cycles_per_year = (365.25 * 86400.0) / t_wake_s
    lifespan_years = battery_joules / (e_cycle_avg * cycles_per_year)

    # Net energy per successfully delivered bit (mJ/bit)
    eta_joules_per_bit = lorawan_bit_energy_efficiency(
        e_cycle=e_cycle_avg,
        payload_bytes=payload_bytes,
        pdr=pdr,
    )
    eta_mj_per_bit = eta_joules_per_bit * 1e3

    # Check Corollary 1 efficiency inversion against baseline
    e_base_cycle = e_comm_avg + e_sleep_avg
    eta_base_joules = lorawan_bit_energy_efficiency(
        e_cycle=e_base_cycle,
        payload_bytes=payload_bytes,
        pdr=pdr_base,
    )
    efficiency_inverted = (eta_joules_per_bit > eta_base_joules) and (scheme == "neural_adr")

    return LoRaWANSimResult(
        scheme=scheme,
        sf=sf,
        n_mac=n_mac if scheme == "neural_adr" else 0,
        t_wake_s=t_wake_s,
        toa_s=toa_s,
        duty_cycle_pct=duty_cycle_frac * 100.0,
        duty_cycle_compliant=duty_cycle_compliant,
        e_comm_j=e_comm_avg,
        e_comp_j=e_comp_avg,
        e_sleep_j=e_sleep_avg,
        e_cycle_j=e_cycle_avg,
        rho_E=rho_E,
        pdr=pdr,
        lifespan_years=lifespan_years,
        eta_mj_per_bit=eta_mj_per_bit,
        efficiency_inverted=efficiency_inverted,
    )


def sweep_lorawan_energy(
    output_csv: Optional[str] = None,
    num_cycles: int = 100,
) -> pd.DataFrame:
    """
    Sweep across N_MAC (10^3 to 10^8), Spreading Factors (SF7 to SF12),
    and Reporting Intervals (900s to 86400s) to demonstrate Theorem 1 and Corollary 1.
    """
    records: List[Dict[str, Any]] = []

    mac_operations_list = [0, 10**3, 10**4, 10**5, 5*10**5, 10**6, 5*10**6, 10**7, 5*10**7, 10**8]
    spreading_factors = [7, 8, 9, 10, 11, 12]
    wake_intervals = [900.0, 3600.0, 14400.0, 86400.0]

    # 1. Sweep MAC operations at default SF7 and 3600s
    for n_mac in mac_operations_list:
        scheme = "classical_adr" if n_mac == 0 else "neural_adr"
        res = run_lorawan_simulation(
            scheme=scheme,
            sf=7,
            n_mac=n_mac,
            t_wake_s=DEFAULT_T_WAKE_S,
            num_cycles=num_cycles,
        )
        records.append({
            "sweep_type": "n_mac_sweep",
            "scheme": res.scheme,
            "sf": res.sf,
            "n_mac": res.n_mac,
            "t_wake_s": res.t_wake_s,
            "toa_ms": res.toa_s * 1e3,
            "duty_cycle_pct": res.duty_cycle_pct,
            "e_comm_mj": res.e_comm_j * 1e3,
            "e_comp_mj": res.e_comp_j * 1e3,
            "e_sleep_mj": res.e_sleep_j * 1e3,
            "e_cycle_mj": res.e_cycle_j * 1e3,
            "rho_E": res.rho_E,
            "pdr": res.pdr,
            "lifespan_years": res.lifespan_years,
            "eta_mj_per_bit": res.eta_mj_per_bit,
            "efficiency_inverted": res.efficiency_inverted,
        })

    # 2. Sweep Spreading Factors for Classical vs Moderate Neural (10^6 MAC)
    for sf in spreading_factors:
        for n_mac in [0, 10**6, 10**7]:
            scheme = "classical_adr" if n_mac == 0 else "neural_adr"
            res = run_lorawan_simulation(
                scheme=scheme,
                sf=sf,
                n_mac=n_mac,
                t_wake_s=DEFAULT_T_WAKE_S,
                num_cycles=num_cycles,
            )
            records.append({
                "sweep_type": "sf_sweep",
                "scheme": res.scheme,
                "sf": res.sf,
                "n_mac": res.n_mac,
                "t_wake_s": res.t_wake_s,
                "toa_ms": res.toa_s * 1e3,
                "duty_cycle_pct": res.duty_cycle_pct,
                "e_comm_mj": res.e_comm_j * 1e3,
                "e_comp_mj": res.e_comp_j * 1e3,
                "e_sleep_mj": res.e_sleep_j * 1e3,
                "e_cycle_mj": res.e_cycle_j * 1e3,
                "rho_E": res.rho_E,
                "pdr": res.pdr,
                "lifespan_years": res.lifespan_years,
                "eta_mj_per_bit": res.eta_mj_per_bit,
                "efficiency_inverted": res.efficiency_inverted,
            })

    # 3. Sweep Reporting Intervals
    for t_wake in wake_intervals:
        for n_mac in [0, 10**6, 10**7]:
            scheme = "classical_adr" if n_mac == 0 else "neural_adr"
            res = run_lorawan_simulation(
                scheme=scheme,
                sf=7,
                n_mac=n_mac,
                t_wake_s=t_wake,
                num_cycles=num_cycles,
            )
            records.append({
                "sweep_type": "wake_sweep",
                "scheme": res.scheme,
                "sf": res.sf,
                "n_mac": res.n_mac,
                "t_wake_s": res.t_wake_s,
                "toa_ms": res.toa_s * 1e3,
                "duty_cycle_pct": res.duty_cycle_pct,
                "e_comm_mj": res.e_comm_j * 1e3,
                "e_comp_mj": res.e_comp_j * 1e3,
                "e_sleep_mj": res.e_sleep_j * 1e3,
                "e_cycle_mj": res.e_cycle_j * 1e3,
                "rho_E": res.rho_E,
                "pdr": res.pdr,
                "lifespan_years": res.lifespan_years,
                "eta_mj_per_bit": res.eta_mj_per_bit,
                "efficiency_inverted": res.efficiency_inverted,
            })

    df = pd.DataFrame(records)
    if output_csv:
        df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    df = sweep_lorawan_energy(output_csv="results/tables/lorawan_energy_summary.csv")
    print(f"LoRaWAN simulation completed. Generated {len(df)} rows.")
    print(df.head(10)[["sweep_type", "scheme", "n_mac", "rho_E", "lifespan_years", "eta_mj_per_bit", "efficiency_inverted"]])
