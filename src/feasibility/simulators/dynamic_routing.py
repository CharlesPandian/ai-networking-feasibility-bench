"""
SimPy Discrete-Event Simulator: Tier 3 Mobile IoT / UAV Swarm Dynamic Routing.

Evaluates Theorem 3 (Convergence-Coherence Regret Bound) in dynamic MANET/FANET
topologies comparing Online Reinforcement Learning against a Stateless
Reactive Routing Heuristic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import simpy

from feasibility.theory import (
    routing_coherence_time,
    routing_convergence_time,
    routing_stationarity_ratio,
    routing_critical_velocity,
    routing_minimax_regret_lower_bound,
)

# Standard Case Study C Parameters
DEFAULT_R_COMM_M = 250.0          # 250 m transmission range
DEFAULT_KAPPA = 1.2               # Geometric overlap factor
DEFAULT_HOP_HORIZON = 4           # Network diameter H = 4 hops
DEFAULT_STATE_DIM = 5             # Average node degree d = 5
DEFAULT_EPSILON = 0.25            # Optimality gap tolerance
DEFAULT_C_0 = 0.18                # Finite-sample complexity constant
DEFAULT_PROBE_RATE_HZ = 20.0      # Active probing rate (pkts/s)
SIM_DURATION_S = 600.0            # 10 minutes simulated horizon


@dataclass
class RoutingSimResult:
    scheme: str
    velocity_mps: float
    t_coh_s: float
    t_conv_s: float
    rho_S: float
    pdr: float
    cumulative_regret: float
    packets_generated: int
    packets_delivered: int
    control_probes_sent: int


def run_dynamic_routing_simulation(
    scheme: str = "online_rl",
    velocity_mps: float = 10.0,
    r_comm: float = DEFAULT_R_COMM_M,
    kappa: float = DEFAULT_KAPPA,
    hop_horizon: int = DEFAULT_HOP_HORIZON,
    state_dim: int = DEFAULT_STATE_DIM,
    epsilon: float = DEFAULT_EPSILON,
    c_0: float = DEFAULT_C_0,
    probe_rate_hz: float = DEFAULT_PROBE_RATE_HZ,
    sim_duration_s: float = SIM_DURATION_S,
    traffic_rate_hz: float = 10.0,  # 10 data packets/s
    seed: int = 42,
) -> RoutingSimResult:
    """
    Run SimPy discrete-event simulation of dynamic mobile wireless routing.
    Models topology coherence epochs, transient policy convergence, and packet delivery.
    """
    rng = np.random.default_rng(seed)
    env = simpy.Environment()

    t_coh = routing_coherence_time(kappa=kappa, r_comm=r_comm, velocity=velocity_mps)
    t_conv = routing_convergence_time(
        c_0=c_0,
        hop_horizon=hop_horizon,
        state_dim=state_dim,
        epsilon=epsilon,
        lambda_probe=probe_rate_hz,
    )
    rho_S = routing_stationarity_ratio(
        kappa=kappa,
        r_comm=r_comm,
        velocity=velocity_mps,
        c_0=c_0,
        hop_horizon=hop_horizon,
        state_dim=state_dim,
        epsilon=epsilon,
        lambda_probe=probe_rate_hz,
    )

    # State tracking
    current_epoch_start = 0.0
    packets_generated = 0
    packets_delivered = 0
    cumulative_regret = 0.0
    control_probes_sent = 0

    # Oracle dynamic optimal PDR
    ORACLE_PDR = 0.96

    # 1. Topology Coherence & Link Expiration Process
    def topology_churn_process():
        nonlocal current_epoch_start, control_probes_sent
        while True:
            # Epoch duration distributed exponentially around T_coh
            epoch_duration = rng.exponential(t_coh)
            yield env.timeout(epoch_duration)
            current_epoch_start = env.now
            # Stateless heuristic triggers lightweight local route discovery on epoch reset
            if scheme == "stateless_reactive":
                control_probes_sent += hop_horizon * state_dim  # RREQ/RREP flood

    # 2. Continuous Active Probing (Online RL requires continuous exploration probes)
    def active_probe_process():
        nonlocal control_probes_sent
        if scheme == "online_rl":
            inter_probe = 1.0 / probe_rate_hz
            while True:
                yield env.timeout(inter_probe)
                control_probes_sent += 1

    # 3. Data Traffic Generation & Packet Routing Process
    def traffic_process():
        nonlocal packets_generated, packets_delivered, cumulative_regret
        inter_arrival = 1.0 / traffic_rate_hz
        while True:
            yield env.timeout(rng.exponential(inter_arrival))
            packets_generated += 1
            time_in_epoch = env.now - current_epoch_start

            if scheme == "online_rl":
                # RL agent starts with poor transient accuracy (exploration & obsolete Q-values)
                # and converges toward 0.94 as time_in_epoch -> t_conv
                pdr_transient = 0.35
                pdr_max = 0.94
                learning_progress = min(1.0, time_in_epoch / t_conv) if t_conv > 0 else 1.0
                instant_pdr = pdr_transient + (pdr_max - pdr_transient) * learning_progress
            else:
                # Stateless reactive heuristic:
                # Discovers path in 15 ms; achieves immediate stable PDR ~ 0.89
                t_discovery = 0.015
                if time_in_epoch < t_discovery:
                    instant_pdr = 0.0  # Buffering/brief discovery delay
                else:
                    instant_pdr = 0.89

            # Regret relative to dynamic oracle
            regret_delta = max(0.0, ORACLE_PDR - instant_pdr)
            cumulative_regret += regret_delta

            # Stochastic packet delivery
            if rng.random() < instant_pdr:
                packets_delivered += 1

    env.process(topology_churn_process())
    if scheme == "online_rl":
        env.process(active_probe_process())
    env.process(traffic_process())

    env.run(until=sim_duration_s)

    pdr = packets_delivered / packets_generated if packets_generated > 0 else 0.0

    return RoutingSimResult(
        scheme=scheme,
        velocity_mps=velocity_mps,
        t_coh_s=t_coh,
        t_conv_s=t_conv,
        rho_S=rho_S,
        pdr=pdr,
        cumulative_regret=cumulative_regret,
        packets_generated=packets_generated,
        packets_delivered=packets_delivered,
        control_probes_sent=control_probes_sent,
    )


def sweep_routing_velocities(
    output_csv: Optional[str] = None,
    sim_duration_s: float = SIM_DURATION_S,
) -> pd.DataFrame:
    """
    Sweep node velocities v from 1 m/s to 45 m/s across Online RL
    and Stateless Reactive Heuristic to demonstrate Theorem 3.
    """
    velocities = [1.0, 2.5, 4.0, 6.51, 10.0, 15.0, 20.0, 30.0, 45.0]
    records: List[Dict[str, Any]] = []

    for v in velocities:
        # 1. Stateless Reactive Heuristic
        res_heur = run_dynamic_routing_simulation(
            scheme="stateless_reactive",
            velocity_mps=v,
            sim_duration_s=sim_duration_s,
            seed=int(v * 10 + 100),
        )
        records.append({
            "scheme": res_heur.scheme,
            "velocity_mps": res_heur.velocity_mps,
            "t_coh_s": res_heur.t_coh_s,
            "t_conv_s": res_heur.t_conv_s,
            "rho_S": res_heur.rho_S,
            "pdr": res_heur.pdr,
            "cumulative_regret": res_heur.cumulative_regret,
            "packets_generated": res_heur.packets_generated,
            "packets_delivered": res_heur.packets_delivered,
            "control_probes_sent": res_heur.control_probes_sent,
        })

        # 2. Online RL Routing
        res_rl = run_dynamic_routing_simulation(
            scheme="online_rl",
            velocity_mps=v,
            sim_duration_s=sim_duration_s,
            seed=int(v * 10 + 200),
        )
        records.append({
            "scheme": res_rl.scheme,
            "velocity_mps": res_rl.velocity_mps,
            "t_coh_s": res_rl.t_coh_s,
            "t_conv_s": res_rl.t_conv_s,
            "rho_S": res_rl.rho_S,
            "pdr": res_rl.pdr,
            "cumulative_regret": res_rl.cumulative_regret,
            "packets_generated": res_rl.packets_generated,
            "packets_delivered": res_rl.packets_delivered,
            "control_probes_sent": res_rl.control_probes_sent,
        })

    df = pd.DataFrame(records)
    if output_csv:
        df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    df = sweep_routing_velocities(output_csv="results/tables/dynamic_routing_summary.csv")
    print(f"Dynamic routing simulation completed. Generated {len(df)} rows.")
    print(df[["scheme", "velocity_mps", "rho_S", "pdr", "cumulative_regret", "control_probes_sent"]])
