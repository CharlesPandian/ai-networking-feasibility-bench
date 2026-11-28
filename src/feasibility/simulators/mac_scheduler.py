"""
SimPy Discrete-Event Simulator: Tier 2 IIoT Edge Gateway M/G/1 MAC Scheduling.

Evaluates Theorem 2 (Queueing Stability & Tail-Latency Bound) comparing
zero-overhead Classical Deficit Round Robin (DRR) / Proportional Fair
against On-Path Neural Packet Scheduling.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import simpy

from feasibility.theory import (
    queueing_mg1_waiting_time,
    queueing_slack_time,
    queueing_latency_ratio,
)

# Standard Case Study B Parameters
DEFAULT_TX_MEAN_S = 0.00040        # 0.40 ms packet transmission mean
DEFAULT_TX_CV = 0.50               # CV = 0.50 (k=4, theta=0.10 ms)
DEFAULT_INFER_MEAN_S = 0.00035     # 0.35 ms neural inference mean
DEFAULT_INFER_CV = 0.40            # CV = 0.40 (k=6.25, theta=0.056 ms)
URLLC_DEADLINE_S = 0.0020          # 2.0 ms 5G/IIoT latency deadline


@dataclass
class MACQueueResult:
    scheme: str
    lambda_pkt: float
    rho: float
    rho_L: float
    t_slack_ms: float
    w_q_mean_ms: float
    w_q_theory_ms: float
    sojourn_mean_ms: float
    p95_sojourn_ms: float
    p99_sojourn_ms: float
    deadline_violation_rate: float
    stable: bool


def run_mac_queue_simulation(
    scheme: str = "neural_scheduler",
    lambda_pkt: float = 600.0,
    tx_mean_s: float = DEFAULT_TX_MEAN_S,
    tx_cv: float = DEFAULT_TX_CV,
    infer_mean_s: float = DEFAULT_INFER_MEAN_S,
    infer_cv: float = DEFAULT_INFER_CV,
    urllc_deadline_s: float = URLLC_DEADLINE_S,
    num_packets: int = 50000,
    seed: int = 42,
) -> MACQueueResult:
    """
    Run SimPy discrete-event simulation of M/G/1 priority/FIFO server queue.
    Service time S = X + I.
    """
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    server = simpy.Resource(env, capacity=1)

    # Gamma distribution parameters for transmission time X
    shape_x = 1.0 / (tx_cv ** 2)
    scale_x = tx_mean_s / shape_x
    var_x = shape_x * (scale_x ** 2)

    # Gamma distribution parameters for inference latency I
    if scheme == "neural_scheduler":
        shape_i = 1.0 / (infer_cv ** 2)
        scale_i = infer_mean_s / shape_i
        var_i = shape_i * (scale_i ** 2)
        e_i = infer_mean_s
    else:
        shape_i = 0.0
        scale_i = 0.0
        var_i = 0.0
        e_i = 0.0

    mu = 1.0 / tx_mean_s
    e_s = tx_mean_s + e_i
    rho = lambda_pkt * e_s
    t_slack = queueing_slack_time(lambda_pkt, mu)
    rho_L = queueing_latency_ratio(e_i, lambda_pkt, mu) if scheme == "neural_scheduler" else 0.0

    # Theoretical Pollaczek-Khinchine mean waiting time
    if rho < 1.0:
        w_q_theory = queueing_mg1_waiting_time(
            lambda_pkt=lambda_pkt,
            mu=mu,
            sigma_X=math.sqrt(var_x),
            t_infer_mean=e_i,
            sigma_I=math.sqrt(var_i),
        )
    else:
        w_q_theory = float("inf")

    # If system is severely unstable (rho > 1.2), limit packet count to avoid unbounded memory
    sim_packets = min(num_packets, 20000) if rho > 1.0 else num_packets

    waiting_times: List[float] = []
    sojourn_times: List[float] = []

    def packet_generator():
        for pkt_id in range(sim_packets):
            inter_arrival = rng.exponential(1.0 / lambda_pkt)
            yield env.timeout(inter_arrival)
            env.process(packet_service(pkt_id))

    def packet_service(pkt_id: int):
        arrive_time = env.now
        with server.request() as req:
            yield req
            start_service = env.now
            wait_time = start_service - arrive_time
            waiting_times.append(wait_time)

            # Draw transmission time X
            x = rng.gamma(shape_x, scale_x)

            # Draw neural inference delay I (if neural scheme)
            i = rng.gamma(shape_i, scale_i) if scheme == "neural_scheduler" else 0.0

            service_duration = x + i
            yield env.timeout(service_duration)

            sojourn = env.now - arrive_time
            sojourn_times.append(sojourn)

    env.process(packet_generator())
    env.run()

    # Discard warm-up period (first 15%)
    cutoff = int(0.15 * len(sojourn_times))
    steady_waits = np.array(waiting_times[cutoff:]) if len(waiting_times) > cutoff else np.array(waiting_times)
    steady_sojourns = np.array(sojourn_times[cutoff:]) if len(sojourn_times) > cutoff else np.array(sojourn_times)

    w_q_mean = float(np.mean(steady_waits)) if len(steady_waits) > 0 else 0.0
    sojourn_mean = float(np.mean(steady_sojourns)) if len(steady_sojourns) > 0 else 0.0
    p95_sojourn = float(np.percentile(steady_sojourns, 95)) if len(steady_sojourns) > 0 else 0.0
    p99_sojourn = float(np.percentile(steady_sojourns, 99)) if len(steady_sojourns) > 0 else 0.0

    violations = np.sum(steady_sojourns > urllc_deadline_s)
    violation_rate = float(violations / len(steady_sojourns)) if len(steady_sojourns) > 0 else 0.0

    return MACQueueResult(
        scheme=scheme,
        lambda_pkt=lambda_pkt,
        rho=rho,
        rho_L=rho_L,
        t_slack_ms=t_slack * 1e3,
        w_q_mean_ms=w_q_mean * 1e3,
        w_q_theory_ms=w_q_theory * 1e3 if not math.isinf(w_q_theory) else float("inf"),
        sojourn_mean_ms=sojourn_mean * 1e3,
        p95_sojourn_ms=p95_sojourn * 1e3,
        p99_sojourn_ms=p99_sojourn * 1e3,
        deadline_violation_rate=violation_rate,
        stable=rho < 1.0,
    )


def sweep_mac_arrival_rates(
    output_csv: Optional[str] = None,
    num_packets: int = 40000,
) -> pd.DataFrame:
    """
    Sweep arrival rates lambda_pkt from 150 to 1,450 pkts/s for both
    Classical DRR and Neural Scheduler to demonstrate Theorem 2.
    """
    lambdas = [150.0, 300.0, 500.0, 700.0, 900.0, 1100.0, 1200.0, 1300.0, 1400.0, 1450.0]
    records: List[Dict[str, Any]] = []

    for lam in lambdas:
        # 1. Classical DRR / Proportional Fair baseline
        res_drr = run_mac_queue_simulation(
            scheme="classical_drr",
            lambda_pkt=lam,
            num_packets=num_packets,
            seed=int(lam + 100),
        )
        records.append({
            "scheme": res_drr.scheme,
            "lambda_pkt": res_drr.lambda_pkt,
            "rho": res_drr.rho,
            "rho_L": res_drr.rho_L,
            "t_slack_ms": res_drr.t_slack_ms,
            "w_q_mean_ms": res_drr.w_q_mean_ms,
            "w_q_theory_ms": res_drr.w_q_theory_ms,
            "sojourn_mean_ms": res_drr.sojourn_mean_ms,
            "p95_sojourn_ms": res_drr.p95_sojourn_ms,
            "p99_sojourn_ms": res_drr.p99_sojourn_ms,
            "deadline_violation_rate": res_drr.deadline_violation_rate,
            "stable": res_drr.stable,
        })

        # 2. Neural Packet Scheduler
        res_nn = run_mac_queue_simulation(
            scheme="neural_scheduler",
            lambda_pkt=lam,
            num_packets=num_packets,
            seed=int(lam + 200),
        )
        records.append({
            "scheme": res_nn.scheme,
            "lambda_pkt": res_nn.lambda_pkt,
            "rho": res_nn.rho,
            "rho_L": res_nn.rho_L,
            "t_slack_ms": res_nn.t_slack_ms,
            "w_q_mean_ms": res_nn.w_q_mean_ms,
            "w_q_theory_ms": res_nn.w_q_theory_ms,
            "sojourn_mean_ms": res_nn.sojourn_mean_ms,
            "p95_sojourn_ms": res_nn.p95_sojourn_ms,
            "p99_sojourn_ms": res_nn.p99_sojourn_ms,
            "deadline_violation_rate": res_nn.deadline_violation_rate,
            "stable": res_nn.stable,
        })

    df = pd.DataFrame(records)
    if output_csv:
        df.to_csv(output_csv, index=False)
    return df


if __name__ == "__main__":
    df = sweep_mac_arrival_rates(output_csv="results/tables/mac_scheduler_summary.csv")
    print(f"MAC Queue simulation completed. Generated {len(df)} rows.")
    print(df[["scheme", "lambda_pkt", "rho", "rho_L", "sojourn_mean_ms", "p99_sojourn_ms", "deadline_violation_rate"]])
