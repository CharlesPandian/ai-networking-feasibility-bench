"""
Integration test suite for the four modular SimPy discrete-event simulators.
"""

import os
import pytest
import pandas as pd

from feasibility.simulators.lorawan_energy import run_lorawan_simulation
from feasibility.simulators.mac_scheduler import run_mac_queue_simulation
from feasibility.simulators.dynamic_routing import run_dynamic_routing_simulation
from feasibility.simulators.sdn_positive_control import run_sdn_simulation


def test_lorawan_simulator_execution():
    """Verify Tier 1 LoRaWAN simulator runs and reflects Theorem 1 energy scaling."""
    res_base = run_lorawan_simulation(scheme="classical_adr", sf=7, n_mac=0, num_cycles=50)
    res_ai_low = run_lorawan_simulation(scheme="neural_adr", sf=7, n_mac=10000, num_cycles=50)
    res_ai_high = run_lorawan_simulation(scheme="neural_adr", sf=7, n_mac=50000000, num_cycles=50)

    assert res_base.lifespan_years > res_ai_low.lifespan_years > res_ai_high.lifespan_years
    assert res_base.duty_cycle_compliant
    assert res_ai_high.rho_E > 1.0  # Inactive budget exceeded
    assert res_ai_high.efficiency_inverted  # Corollary 1 verified


def test_mac_scheduler_simulator_execution():
    """Verify Tier 2 MAC queue simulator runs and demonstrates Theorem 2 tail latency explosion."""
    res_drr = run_mac_queue_simulation(scheme="classical_drr", lambda_pkt=1200.0, num_packets=10000)
    res_ai = run_mac_queue_simulation(scheme="neural_scheduler", lambda_pkt=1200.0, num_packets=10000)

    assert res_drr.stable
    assert res_ai.stable  # rho = 0.90
    assert res_ai.w_q_mean_ms > res_drr.w_q_mean_ms * 5.0
    assert res_ai.p99_sojourn_ms > res_drr.p99_sojourn_ms * 5.0
    assert res_ai.deadline_violation_rate > 0.50  # Over 50% URLLC violation
    assert res_drr.deadline_violation_rate < 0.05


def test_dynamic_routing_simulator_execution():
    """Verify Tier 3 dynamic routing simulator demonstrates Theorem 3 regret bound."""
    # Sub-critical velocity (v = 1.0 m/s, rho_S < 1)
    res_sub = run_dynamic_routing_simulation(scheme="online_rl", velocity_mps=1.0, sim_duration_s=100.0)
    # Super-critical velocity (v = 30.0 m/s, rho_S >> 1)
    res_super = run_dynamic_routing_simulation(scheme="online_rl", velocity_mps=30.0, sim_duration_s=100.0)

    assert res_sub.pdr > res_super.pdr
    assert res_super.rho_S > 1.0
    assert res_super.cumulative_regret > res_sub.cumulative_regret


def test_sdn_positive_control_execution():
    """Verify Tier 4 Positive Control demonstrates AI advantage inside feasibility envelope."""
    res_ecmp = run_sdn_simulation(scheme="static_ecmp", burst_load_mbps=200.0, sim_duration_s=60.0)
    res_ai = run_sdn_simulation(scheme="ai_traffic_engineering", burst_load_mbps=200.0, sim_duration_s=60.0)

    assert res_ai.feasible
    assert res_ai.packet_loss_rate_pct < res_ecmp.packet_loss_rate_pct
    assert res_ai.max_link_utilization_pct < res_ecmp.max_link_utilization_pct


def test_results_tables_exist():
    """Verify all four summary CSV tables are generated and populated."""
    table_files = [
        "results/tables/lorawan_energy_summary.csv",
        "results/tables/mac_scheduler_summary.csv",
        "results/tables/dynamic_routing_summary.csv",
        "results/tables/sdn_positive_control_summary.csv",
    ]
    for table_path in table_files:
        assert os.path.exists(table_path), f"Missing table: {table_path}"
        df = pd.read_csv(table_path)
        assert len(df) > 0, f"Table {table_path} is empty"
