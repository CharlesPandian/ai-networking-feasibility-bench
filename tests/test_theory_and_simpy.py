"""
Unit and Monte Carlo verification test suite for feasibility theory and SimPy models.
"""

import math
import random
import numpy as np
import pytest
import simpy

from feasibility.theory import (
    FeasibilityEnvelope,
    compute_feasibility_envelope,
    lorawan_time_on_air,
    lorawan_cycle_energy,
    lorawan_max_mac_operations,
    lorawan_active_budget_ceiling,
    lorawan_bit_energy_efficiency,
    lorawan_bit_efficiency_inversion_threshold,
    queueing_effective_service_moments,
    queueing_slack_time,
    queueing_latency_ratio,
    queueing_mg1_waiting_time,
    routing_coherence_time,
    routing_convergence_time,
    routing_stationarity_ratio,
    routing_critical_velocity,
    routing_minimax_regret_lower_bound,
    verify_symbolic_pk_stability,
    verify_symbolic_lorawan_lifespan,
    verify_symbolic_critical_velocity,
    verify_symbolic_efficiency_inversion,
    verify_symbolic_all,
    SX1276_P_SLEEP,
    SX1276_P_TX,
    SX1276_P_RX,
    SX1276_T_RX_DEFAULT,
    E_MAC_DEFAULT,
)


# ============================================================================
# 1. SYMBOLIC IDENTITY TESTS
# ============================================================================

def test_symbolic_verifications():
    """Verify all closed-form mathematical derivations via SymPy symbolic engine."""
    results = verify_symbolic_all()
    assert results["pk_stability"], "M/G/1 P-K formula must diverge as rho_L -> 1"
    assert results["lorawan_lifespan"], "Theorem 1 N_MAC_max must conserve exact alpha lifespan"
    assert results["critical_velocity"], "Theorem 3 v_crit must correspond exactly to rho_S = 1"
    assert results["efficiency_inversion"], "Corollary 1 threshold must match symbolic inversion point"


# ============================================================================
# 2. BOUNDARY ASYMPTOTES & ENVELOPE TESTS
# ============================================================================

def test_feasibility_envelope_interior():
    """Verify feasibility envelope interior predicate and distance margins."""
    # Feasible point
    env_ok = FeasibilityEnvelope(rho_E=0.2, rho_L=0.5, rho_S=0.8, eps_E=1.0)
    assert env_ok.is_feasible
    m_E, m_L, m_S = env_ok.margins()
    assert pytest.approx(m_E) == 0.8
    assert pytest.approx(m_L) == 0.5
    assert pytest.approx(m_S) == 0.2

    # Infeasible points: boundary violations
    assert not FeasibilityEnvelope(rho_E=1.1, rho_L=0.5, rho_S=0.5).is_feasible
    assert not FeasibilityEnvelope(rho_E=0.5, rho_L=1.0, rho_S=0.5).is_feasible
    assert not FeasibilityEnvelope(rho_E=0.5, rho_L=0.5, rho_S=1.05).is_feasible


def test_lorawan_toa_and_lifespan_asymptote():
    """Verify Semtech SX1276 ToA and lifespan conservation at N_MAC_max."""
    sf = 7
    bw = 125000.0
    payload = 16  # bytes
    toa = lorawan_time_on_air(sf, bw, payload)
    assert 0.03 < toa < 0.10, f"SX1276 ToA for SF7 16B should be ~41-55 ms, got {toa}"

    # Cycle energy test
    t_wake = 60.0  # 60s duty cycle
    c_batt = 28512.0  # 2400 mAh @ 3.3V in Joules

    res_base = lorawan_cycle_energy(t_wake=t_wake, payload_bytes=payload, sf=sf, bw_hz=bw, n_mac=0)
    e_base = res_base["e_cycle"]
    l_base = (c_batt * t_wake) / e_base

    alpha = 0.90  # Target: retain 90% of classical lifespan
    n_mac_max = lorawan_max_mac_operations(
        alpha=alpha,
        e_sleep=res_base["e_sleep"],
        e_comm=res_base["e_comm"],
        e_mac=E_MAC_DEFAULT,
    )

    res_ai = lorawan_cycle_energy(t_wake=t_wake, payload_bytes=payload, sf=sf, bw_hz=bw, n_mac=n_mac_max)
    l_ai = (c_batt * t_wake) / res_ai["e_cycle"]

    # Verify L_ai is at least alpha * L_base, within floor rounding discretization
    assert l_ai >= alpha * l_base
    # If we add 1 more MAC operation, it should drop below alpha * L_base
    res_ai_plus = lorawan_cycle_energy(t_wake=t_wake, payload_bytes=payload, sf=sf, bw_hz=bw, n_mac=n_mac_max + 1)
    l_ai_plus = (c_batt * t_wake) / res_ai_plus["e_cycle"]
    assert l_ai_plus < alpha * l_base


def test_queueing_stability_asymptote():
    """Verify Pollaczek-Khinchine waiting time diverges to infinity as rho_L -> 1."""
    mu = 1000.0  # 1 ms packet transmission
    lambda_pkt = 500.0
    sigma_X = 1.0 / mu
    t_slack = queueing_slack_time(lambda_pkt, mu)
    assert pytest.approx(t_slack) == 0.001  # 1 ms slack

    # Latency ratio below 1
    w_q_low = queueing_mg1_waiting_time(lambda_pkt, mu, sigma_X, t_infer_mean=0.1 * t_slack)
    w_q_med = queueing_mg1_waiting_time(lambda_pkt, mu, sigma_X, t_infer_mean=0.5 * t_slack)
    w_q_high = queueing_mg1_waiting_time(lambda_pkt, mu, sigma_X, t_infer_mean=0.95 * t_slack)

    assert w_q_low < w_q_med < w_q_high

    # As rho_L approaches 1, W_q explodes
    assert w_q_high > 10 * w_q_low

    # Boundary at rho_L >= 1
    w_q_crit = queueing_mg1_waiting_time(lambda_pkt, mu, sigma_X, t_infer_mean=t_slack)
    assert w_q_crit == float("inf")

    w_q_overflow = queueing_mg1_waiting_time(lambda_pkt, mu, sigma_X, t_infer_mean=1.5 * t_slack)
    assert w_q_overflow == float("inf")


def test_routing_critical_velocity():
    """Verify routing stationarity ratio rho_S = 1 exactly at v = v_crit."""
    kappa = 0.5
    r_comm = 250.0
    c_0 = 10.0
    hop_h = 4
    state_d = 16
    eps = 0.05
    lam_p = 10.0

    v_crit = routing_critical_velocity(
        kappa=kappa,
        r_comm=r_comm,
        c_0=c_0,
        hop_horizon=hop_h,
        state_dim=state_d,
        epsilon=eps,
        lambda_probe=lam_p,
    )
    assert v_crit > 0

    rho_S_crit = routing_stationarity_ratio(
        kappa=kappa,
        r_comm=r_comm,
        velocity=v_crit,
        c_0=c_0,
        hop_horizon=hop_h,
        state_dim=state_d,
        epsilon=eps,
        lambda_probe=lam_p,
    )
    assert pytest.approx(rho_S_crit, rel=1e-6) == 1.0

    # Sub-critical velocity: rho_S < 1 (feasible)
    rho_S_sub = routing_stationarity_ratio(
        kappa=kappa,
        r_comm=r_comm,
        velocity=0.5 * v_crit,
        c_0=c_0,
        hop_horizon=hop_h,
        state_dim=state_d,
        epsilon=eps,
        lambda_probe=lam_p,
    )
    assert rho_S_sub < 1.0

    # Super-critical velocity: rho_S > 1 (infeasible)
    rho_S_super = routing_stationarity_ratio(
        kappa=kappa,
        r_comm=r_comm,
        velocity=2.0 * v_crit,
        c_0=c_0,
        hop_horizon=hop_h,
        state_dim=state_d,
        epsilon=eps,
        lambda_probe=lam_p,
    )
    assert rho_S_super > 1.0


# ============================================================================
# 3. DETERMINISTIC SEEDED SIMPY MONTE CARLO CONVERGENCE TESTS
# ============================================================================

def run_simpy_mg1_queue(
    lambda_pkt: float,
    mu: float,
    t_infer_mean: float,
    sigma_I: float,
    num_packets: int,
    seed: int = 42,
) -> float:
    """
    SimPy discrete-event simulation of an M/G/1 queue with AI inference delay.
    Service time S = X + I, where X ~ Exp(mu) and I ~ Gaussian(t_infer_mean, sigma_I) (truncated at 0).
    """
    rng = np.random.default_rng(seed)
    env = simpy.Environment()
    server = simpy.Resource(env, capacity=1)

    waiting_times = []

    def packet_process(pkt_id: int):
        arrive_time = env.now
        with server.request() as req:
            yield req
            wait = env.now - arrive_time
            waiting_times.append(wait)

            # Service time: transmission X ~ Exp(mu), inference I ~ Norm(t_infer_mean, sigma_I)
            x = rng.exponential(1.0 / mu)
            i = max(0.0, rng.normal(t_infer_mean, sigma_I)) if sigma_I > 0 else t_infer_mean
            service_duration = x + i
            yield env.timeout(service_duration)

    def packet_generator():
        for pkt_id in range(num_packets):
            inter_arrival = rng.exponential(1.0 / lambda_pkt)
            yield env.timeout(inter_arrival)
            env.process(packet_process(pkt_id))

    env.process(packet_generator())
    env.run()

    # Discard warm-up period (first 20% of packets)
    warmup_cutoff = int(0.2 * len(waiting_times))
    steady_state_waits = waiting_times[warmup_cutoff:]
    return float(np.mean(steady_state_waits))


def test_simpy_mg1_queue_convergence():
    """
    Verify SimPy discrete-event M/G/1 queue converges to closed-form
    Pollaczek-Khinchine formula within 5% Monte Carlo tolerance.
    """
    mu = 1000.0          # 1 ms mean transmission
    sigma_X = 1.0 / mu   # Exp distribution standard deviation
    lambda_pkt = 500.0   # 500 pkts/s
    t_infer_mean = 0.0004  # 0.4 ms inference delay
    sigma_I = 0.00005      # 0.05 ms inference jitter

    # Analytical P-K waiting time
    expected_w_q = queueing_mg1_waiting_time(
        lambda_pkt=lambda_pkt,
        mu=mu,
        sigma_X=sigma_X,
        t_infer_mean=t_infer_mean,
        sigma_I=sigma_I,
    )

    # Run discrete-event simulation with 40,000 packets
    simulated_w_q = run_simpy_mg1_queue(
        lambda_pkt=lambda_pkt,
        mu=mu,
        t_infer_mean=t_infer_mean,
        sigma_I=sigma_I,
        num_packets=40000,
        seed=1337,
    )

    relative_error = abs(simulated_w_q - expected_w_q) / expected_w_q
    print(f"\nM/G/1 SimPy: Expected W_q={expected_w_q*1000:.3f} ms, SimPy={simulated_w_q*1000:.3f} ms, RelError={relative_error*100:.2f}%")
    assert relative_error < 0.05, f"SimPy waiting time error {relative_error*100:.2f}% exceeds 5% threshold"


def run_simpy_lorawan_energy_simulation(
    num_cycles: int,
    t_wake_mean: float,
    payload_bytes: int,
    sf: int,
    bw_hz: float,
    n_mac: int,
    seed: int = 42,
) -> float:
    """
    SimPy discrete-event model of a duty-cycled sensor node tracking real-time
    energy states (Sleep -> Wake/Infer -> TX -> RX -> Sleep).
    """
    rng = np.random.default_rng(seed)
    env = simpy.Environment()

    toa = lorawan_time_on_air(sf=sf, bw_hz=bw_hz, payload_bytes=payload_bytes)
    t_rx = SX1276_T_RX_DEFAULT
    t_comp = n_mac * (1.0 / 48e6)

    total_energy = 0.0

    def sensor_duty_cycle():
        nonlocal total_energy
        for _ in range(num_cycles):
            # Stochastic wake interval centered around t_wake_mean
            cycle_period = rng.uniform(0.95 * t_wake_mean, 1.05 * t_wake_mean)
            active_time = toa + t_rx + t_comp
            sleep_time = max(0.0, cycle_period - active_time)

            # 1. Computation phase
            e_comp = n_mac * E_MAC_DEFAULT
            yield env.timeout(t_comp)

            # 2. Transmission phase
            e_tx = SX1276_P_TX * toa
            yield env.timeout(toa)

            # 3. Reception phase
            e_rx = SX1276_P_RX * t_rx
            yield env.timeout(t_rx)

            # 4. Sleep phase
            e_sleep = SX1276_P_SLEEP * sleep_time
            yield env.timeout(sleep_time)

            total_energy += (e_comp + e_tx + e_rx + e_sleep)

    env.process(sensor_duty_cycle())
    env.run()

    return total_energy / num_cycles


def test_simpy_lorawan_energy_convergence():
    """
    Verify SimPy discrete-event energy consumption matches analytical cycle energy
    within 1% tolerance across 500 simulated duty cycles.
    """
    sf = 8
    bw = 125000.0
    payload = 32
    t_wake = 120.0  # 2 minute reporting interval
    n_mac = 50000

    analytical = lorawan_cycle_energy(
        t_wake=t_wake,
        payload_bytes=payload,
        sf=sf,
        bw_hz=bw,
        n_mac=n_mac,
    )
    expected_cycle_energy = analytical["e_cycle"]

    simulated_cycle_energy = run_simpy_lorawan_energy_simulation(
        num_cycles=500,
        t_wake_mean=t_wake,
        payload_bytes=payload,
        sf=sf,
        bw_hz=bw,
        n_mac=n_mac,
        seed=2026,
    )

    relative_error = abs(simulated_cycle_energy - expected_cycle_energy) / expected_cycle_energy
    print(f"\nLoRaWAN SimPy: Expected E_cycle={expected_cycle_energy*1000:.3f} mJ, SimPy={simulated_cycle_energy*1000:.3f} mJ, RelError={relative_error*100:.2f}%")
    assert relative_error < 0.01, f"SimPy energy error {relative_error*100:.2f}% exceeds 1% tolerance"
