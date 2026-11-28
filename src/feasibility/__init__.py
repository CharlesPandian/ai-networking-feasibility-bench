"""
ai-networking-feasibility-bench: Core analytical feasibility models and verification tools.
"""

from .theory import (
    FeasibilityEnvelope,
    lorawan_time_on_air,
    lorawan_cycle_energy,
    lorawan_max_mac_operations,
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
    verify_symbolic_all,
)

__all__ = [
    "FeasibilityEnvelope",
    "lorawan_time_on_air",
    "lorawan_cycle_energy",
    "lorawan_max_mac_operations",
    "lorawan_bit_energy_efficiency",
    "lorawan_bit_efficiency_inversion_threshold",
    "queueing_effective_service_moments",
    "queueing_slack_time",
    "queueing_latency_ratio",
    "queueing_mg1_waiting_time",
    "routing_coherence_time",
    "routing_convergence_time",
    "routing_stationarity_ratio",
    "routing_critical_velocity",
    "routing_minimax_regret_lower_bound",
    "verify_symbolic_all",
]
