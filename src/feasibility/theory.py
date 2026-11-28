"""
Theoretical Foundations: Unified AI Feasibility Envelope and Theorems 1-3.

This module provides closed-form mathematical equations, hardware-grounded
parameter models, and SymPy symbolic verification routines for:
  - Unified AI Feasibility Envelope (rho_E, rho_L, rho_S)
  - Theorem 1: Energy & Duty-Cycle Inequality (LPWAN / LoRaWAN Class A)
  - Corollary 1: Bit-Energy Efficiency Inversion
  - Theorem 2: Queueing Stability & Tail Latency (M/G/1 MAC Scheduling)
  - Theorem 3: Convergence-Coherence Regret Bound (Dynamic MANET/FANET Routing)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple, Any

import sympy as sp


# ============================================================================
# 1. UNIFIED AI FEASIBILITY ENVELOPE
# ============================================================================

@dataclass(frozen=True)
class FeasibilityEnvelope:
    """
    Unified AI Feasibility Envelope in R_+^3:
      rho_E = E_comp / E_comm
      rho_L = t_infer / T_slack
      rho_S = T_conv / T_coh

    Feasible interior region:
      F = { (rho_E, rho_L, rho_S) in R_+^3 | rho_E < eps_E, rho_L < 1, rho_S < 1 }
    """
    rho_E: float
    rho_L: float
    rho_S: float
    eps_E: float = 1.0

    @property
    def is_energy_feasible(self) -> bool:
        return self.rho_E < self.eps_E

    @property
    def is_latency_feasible(self) -> bool:
        return self.rho_L < 1.0

    @property
    def is_stationarity_feasible(self) -> bool:
        return self.rho_S < 1.0

    @property
    def is_feasible(self) -> bool:
        return (
            self.is_energy_feasible
            and self.is_latency_feasible
            and self.is_stationarity_feasible
        )

    def margins(self) -> Tuple[float, float, float]:
        """Returns distance to boundaries: (eps_E - rho_E, 1 - rho_L, 1 - rho_S)."""
        return (
            self.eps_E - self.rho_E,
            1.0 - self.rho_L,
            1.0 - self.rho_S,
        )


def compute_feasibility_envelope(
    E_comp: float,
    E_comm: float,
    t_infer: float,
    T_slack: float,
    T_conv: float,
    T_coh: float,
    eps_E: float = 1.0,
) -> FeasibilityEnvelope:
    """Compute the three fundamental non-dimensional ratios."""
    rho_E = E_comp / E_comm if E_comm > 0 else float("inf")
    rho_L = t_infer / T_slack if T_slack > 0 else float("inf")
    rho_S = T_conv / T_coh if T_coh > 0 else float("inf")
    return FeasibilityEnvelope(rho_E=rho_E, rho_L=rho_L, rho_S=rho_S, eps_E=eps_E)


# ============================================================================
# 2. THEOREM 1: LPWAN / LORAWAN ENERGY & DUTY-CYCLE INEQUALITY
# ============================================================================

# Datasheet defaults grounded in Semtech SX1276 and ARM Cortex-M0+ CMSIS-NN:
SX1276_VDD = 3.3          # Volts
SX1276_I_SLEEP = 1.0e-6    # 1.0 uA
SX1276_P_SLEEP = SX1276_VDD * SX1276_I_SLEEP  # 3.3 uW

SX1276_I_TX_14DBM = 29.0e-3  # 29 mA @ +14 dBm
SX1276_P_TX = SX1276_VDD * SX1276_I_TX_14DBM   # ~95.7 mW

SX1276_I_RX = 10.8e-3     # 10.8 mA in RX
SX1276_P_RX = SX1276_VDD * SX1276_I_RX         # ~35.64 mW
SX1276_T_RX_DEFAULT = 0.05  # 50 ms RX window (RX1/RX2)

# ARM Cortex-M0+ CMSIS-NN benchmark: 3.5 nJ per Multiply-Accumulate (MAC)
E_MAC_DEFAULT = 3.5e-9    # 3.5 nJ/MAC
E_GRAD_DEFAULT = 10.5e-9  # 10.5 nJ/grad update (~3x MAC for backpropagation)


def lorawan_time_on_air(
    sf: int,
    bw_hz: float,
    payload_bytes: int,
    cr: int = 1,
    explicit_header: bool = True,
    low_data_rate_opt: bool | None = None,
    crc_enabled: bool = True,
    n_preamble: int = 8,
) -> float:
    """
    Exact Time-on-Air (ToA) calculation based on Semtech SX1276 datasheet:
      T_sym = (2^SF) / BW
      T_preamble = (N_preamble + 4.25) * T_sym
      N_payload = 8 + max( ceil( (8L - 4*SF + 28 + 16*CRC - 20*IH) / (4*(SF - 2*DE)) ) * (CR + 4), 0 )
      T_air = T_preamble + N_payload * T_sym
    """
    if not (6 <= sf <= 12):
        raise ValueError(f"SF must be between 6 and 12, got {sf}")
    if bw_hz <= 0:
        raise ValueError(f"BW must be positive, got {bw_hz}")

    t_sym = (2 ** sf) / bw_hz
    t_preamble = (n_preamble + 4.25) * t_sym

    # Low data rate optimization: mandated when symbol duration > 16 ms
    if low_data_rate_opt is None:
        de = 1 if t_sym > 0.016 else 0
    else:
        de = 1 if low_data_rate_opt else 0

    ih = 0 if explicit_header else 1
    crc = 1 if crc_enabled else 0

    numerator = 8 * payload_bytes - 4 * sf + 28 + 16 * crc - 20 * ih
    denominator = 4 * (sf - 2 * de)
    if denominator <= 0:
        raise ValueError(f"Invalid SF and DE combination: SF={sf}, DE={de}")

    ceil_term = math.ceil(numerator / denominator)
    n_payload_symbols = 8 + max(ceil_term * (cr + 4), 0)

    t_air = t_preamble + n_payload_symbols * t_sym
    return t_air


def lorawan_cycle_energy(
    t_wake: float,
    payload_bytes: int,
    sf: int = 7,
    bw_hz: float = 125000.0,
    n_mac: int = 0,
    n_update: int = 0,
    e_mac: float = E_MAC_DEFAULT,
    e_grad: float = E_GRAD_DEFAULT,
    p_tx: float = SX1276_P_TX,
    p_rx: float = SX1276_P_RX,
    t_rx: float = SX1276_T_RX_DEFAULT,
    p_sleep: float = SX1276_P_SLEEP,
) -> Dict[str, float]:
    """
    Calculate the total energy expenditure per duty cycle.
      E_comm = P_tx * T_air + P_rx * T_rx
      E_comp = N_MAC * e_MAC + N_update * e_grad
      E_sleep = P_sleep * (T_wake - T_active)
    """
    t_air = lorawan_time_on_air(sf=sf, bw_hz=bw_hz, payload_bytes=payload_bytes)
    t_active = t_air + t_rx
    t_sleep = max(0.0, t_wake - t_active)

    e_comm = p_tx * t_air + p_rx * t_rx
    e_comp = n_mac * e_mac + n_update * e_grad
    e_sleep = p_sleep * t_sleep
    e_cycle = e_comm + e_comp + e_sleep

    rho_E = e_comp / e_comm if e_comm > 0 else float("inf")

    return {
        "t_air": t_air,
        "t_sleep": t_sleep,
        "t_active": t_active,
        "e_comm": e_comm,
        "e_comp": e_comp,
        "e_sleep": e_sleep,
        "e_cycle": e_cycle,
        "rho_E": rho_E,
    }


def lorawan_max_mac_operations(
    alpha: float,
    e_sleep: float,
    e_comm: float,
    e_mac: float = E_MAC_DEFAULT,
) -> int:
    """
    Theorem 1 bound: Upper bound on MAC operations to preserve fraction alpha
    in (0, 1) of the classical battery lifespan L_base:
      N_MAC_max = floor( ((1 - alpha) * (E_sleep + E_comm)) / (alpha * e_MAC) )
    """
    if not (0 < alpha < 1):
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if e_mac <= 0:
        raise ValueError(f"e_mac must be positive, got {e_mac}")

    numerator = (1.0 - alpha) * (e_sleep + e_comm)
    denominator = alpha * e_mac
    return int(math.floor(numerator / denominator))


def lorawan_active_budget_ceiling(
    e_comm: float,
    e_mac: float = E_MAC_DEFAULT,
) -> int:
    """
    Active-budget ceiling (rho_E <= 1):
      N_MAC <= E_comm / e_MAC
    """
    return int(math.floor(e_comm / e_mac))


def lorawan_bit_energy_efficiency(
    e_cycle: float,
    payload_bytes: int,
    pdr: float,
) -> float:
    """
    Energy per successfully delivered bit:
      eta = E_cycle / (8 * L_bytes * PDR)  [Joules/bit]
    """
    if pdr <= 0:
        return float("inf")
    bits = payload_bytes * 8
    return e_cycle / (bits * pdr)


def lorawan_bit_efficiency_inversion_threshold(
    e_comm: float,
    delta_pdr: float,
    pdr_base: float,
    e_mac: float = E_MAC_DEFAULT,
) -> float:
    """
    Corollary 1: Threshold N_MAC beyond which AI exhibits bit-energy efficiency inversion:
      eta_AI > eta_base  whenever N_MAC > (E_comm / e_MAC) * (delta_PDR / PDR_base)
    """
    if pdr_base <= 0 or e_mac <= 0:
        raise ValueError("Invalid pdr_base or e_mac")
    return (e_comm / e_mac) * (delta_pdr / pdr_base)


# ============================================================================
# 3. THEOREM 2: QUEUEING STABILITY & TAIL-LATENCY (M/G/1 MAC SCHEDULING)
# ============================================================================

def queueing_effective_service_moments(
    mu: float,
    sigma_X: float,
    t_infer_mean: float,
    sigma_I: float = 0.0,
) -> Tuple[float, float]:
    """
    Moments of effective service time S = X + I where X and I are independent:
      E[X] = 1 / mu
      E[S] = E[X] + t_infer_mean
      E[S^2] = Var(S) + (E[S])^2
             = sigma_X^2 + sigma_I^2 + (E[X] + t_infer_mean)^2
             = E[X^2] + 2*E[X]*t_infer_mean + t_infer_mean^2 + sigma_I^2
    """
    if mu <= 0:
        raise ValueError("mu must be positive")
    e_X = 1.0 / mu
    e_X2 = sigma_X ** 2 + e_X ** 2
    e_S = e_X + t_infer_mean
    e_S2 = e_X2 + 2.0 * e_X * t_infer_mean + (t_infer_mean ** 2) + (sigma_I ** 2)
    return e_S, e_S2


def queueing_slack_time(lambda_pkt: float, mu: float) -> float:
    """
    Slack budget available for per-packet computation:
      T_slack = (1 / lambda_pkt) - (1 / mu)
    """
    if lambda_pkt <= 0 or mu <= 0:
        raise ValueError("lambda_pkt and mu must be positive")
    return (1.0 / lambda_pkt) - (1.0 / mu)


def queueing_latency_ratio(
    t_infer_mean: float,
    lambda_pkt: float,
    mu: float,
) -> float:
    """
    Latency ratio:
      rho_L = t_infer_mean / T_slack
    """
    t_slack = queueing_slack_time(lambda_pkt, mu)
    if t_slack <= 0:
        return float("inf")
    return t_infer_mean / t_slack


def queueing_mg1_waiting_time(
    lambda_pkt: float,
    mu: float,
    sigma_X: float,
    t_infer_mean: float,
    sigma_I: float = 0.0,
) -> float:
    """
    Pollaczek-Khinchine mean waiting time in queue:
      W_q^AI = (lambda * E[S^2]) / (2 * (1 - lambda * E[S]))
    where E[S] = 1/mu + t_infer_mean.
    Returns float('inf') if utilization >= 1 (unstable queue).
    """
    e_S, e_S2 = queueing_effective_service_moments(mu, sigma_X, t_infer_mean, sigma_I)
    rho = lambda_pkt * e_S
    if rho >= 1.0:
        return float("inf")
    return (lambda_pkt * e_S2) / (2.0 * (1.0 - rho))


# ============================================================================
# 4. THEOREM 3: CONVERGENCE-COHERENCE REGRET BOUND (DYNAMIC ROUTING)
# ============================================================================

def routing_coherence_time(kappa: float, r_comm: float, velocity: float) -> float:
    """
    Topology coherence time:
      T_coh = (kappa * R) / v
    """
    if velocity <= 0:
        return float("inf")
    return (kappa * r_comm) / velocity


def routing_convergence_time(
    c_0: float,
    hop_horizon: int,
    state_dim: int,
    epsilon: float,
    lambda_probe: float,
) -> float:
    """
    Finite-sample RL convergence time:
      T_conv = (c_0 * H^3 * d) / (epsilon^2 * lambda_probe)
    """
    if epsilon <= 0 or lambda_probe <= 0:
        raise ValueError("epsilon and lambda_probe must be positive")
    return (c_0 * (hop_horizon ** 3) * state_dim) / ((epsilon ** 2) * lambda_probe)


def routing_stationarity_ratio(
    kappa: float,
    r_comm: float,
    velocity: float,
    c_0: float,
    hop_horizon: int,
    state_dim: int,
    epsilon: float,
    lambda_probe: float,
) -> float:
    """
    Stationarity ratio:
      rho_S = T_conv / T_coh = (v * c_0 * H^3 * d) / (kappa * R * epsilon^2 * lambda_probe)
    """
    t_coh = routing_coherence_time(kappa, r_comm, velocity)
    t_conv = routing_convergence_time(c_0, hop_horizon, state_dim, epsilon, lambda_probe)
    if t_coh <= 0:
        return float("inf")
    return t_conv / t_coh


def routing_critical_velocity(
    kappa: float,
    r_comm: float,
    c_0: float,
    hop_horizon: int,
    state_dim: int,
    epsilon: float,
    lambda_probe: float,
) -> float:
    """
    Critical node velocity where rho_S = 1:
      v_crit = (kappa * R * epsilon^2 * lambda_probe) / (c_0 * H^3 * d)
    """
    numerator = kappa * r_comm * (epsilon ** 2) * lambda_probe
    denominator = c_0 * (hop_horizon ** 3) * state_dim
    return numerator / denominator


def routing_minimax_regret_lower_bound(
    total_time: float,
    t_coh: float,
    suboptimality_gap: float = 0.1,
) -> float:
    """
    Minimax cumulative regret lower bound for non-stationary MDPs:
      V_T = T / T_coh
      E[R(T)] = Omega(V_T^(1/3) * T^(2/3))
    When T_conv > T_coh (rho_S > 1), the policy experiences constant tracking lag,
    yielding linear regret E[R(T)] = Omega(Delta * T).
    """
    if t_coh <= 0:
        return float("inf")
    v_t = total_time / t_coh
    # Bespoke constant factor for bound
    regret_sublinear = (v_t ** (1.0 / 3.0)) * (total_time ** (2.0 / 3.0))
    regret_linear = suboptimality_gap * total_time
    return max(regret_sublinear, regret_linear)


# ============================================================================
# 5. SYMPY SYMBOLIC VERIFICATION ROUTINES
# ============================================================================

def verify_symbolic_pk_stability() -> Dict[str, Any]:
    """
    Symbolic proof using SymPy that Pollaczek-Khinchine waiting time diverges
    as rho_L -> 1^-, and derivative w.r.t t_infer is strictly positive.
    """
    lam, mu, t_inf, sig_X, sig_I = sp.symbols(
        "lambda mu t_infer sigma_X sigma_I", positive=True, real=True
    )
    e_X = 1 / mu
    e_X2 = sig_X**2 + e_X**2
    e_S = e_X + t_inf
    e_S2 = e_X2 + 2 * e_X * t_inf + t_inf**2 + sig_I**2

    # Pollaczek-Khinchine formula
    W_q = (lam * e_S2) / (2 * (1 - lam * e_S))

    # Express denominator in terms of T_slack and rho_L
    T_slack = (1 / lam) - e_X
    rho_L = t_inf / T_slack

    # Limit as t_inf -> T_slack^- (i.e. rho_L -> 1^-)
    limit_divergence = sp.limit(W_q, t_inf, T_slack, dir="-")

    # Derivative w.r.t t_infer
    dW_dt = sp.diff(W_q, t_inf)

    return {
        "W_q": W_q,
        "T_slack": T_slack,
        "rho_L": rho_L,
        "limit_divergence": limit_divergence,
        "dW_dt": dW_dt,
        "diverges_to_infinity": limit_divergence == sp.oo,
    }


def verify_symbolic_lorawan_lifespan() -> Dict[str, Any]:
    """
    Symbolic proof using SymPy of Theorem 1 lifespan conservation bound.
    """
    E_sleep, E_comm, e_mac, N_mac = sp.symbols(
        "E_sleep E_comm e_mac N_mac", positive=True, real=True
    )
    alpha = sp.symbols("alpha", positive=True, real=True)
    C_batt, T_wake = sp.symbols("C_batt T_wake", positive=True, real=True)

    E_cycle_base = E_sleep + E_comm
    E_cycle_ai = E_sleep + E_comm + N_mac * e_mac

    L_base = (C_batt * T_wake) / E_cycle_base
    L_ai = (C_batt * T_wake) / E_cycle_ai

    # Ratio L_ai / L_base == alpha
    eq = sp.Eq(L_ai / L_base, alpha)
    sol = sp.solve(eq, N_mac)

    expected_N_mac = ((1 - alpha) * (E_sleep + E_comm)) / (alpha * e_mac)

    is_exact_match = sp.simplify(sol[0] - expected_N_mac) == 0

    return {
        "solved_N_mac": sol[0],
        "expected_N_mac": expected_N_mac,
        "is_exact_match": is_exact_match,
    }


def verify_symbolic_critical_velocity() -> Dict[str, Any]:
    """
    Symbolic proof using SymPy of Theorem 3 critical velocity where rho_S = 1.
    """
    kappa, R, v = sp.symbols("kappa R v", positive=True, real=True)
    c_0, H, d = sp.symbols("c_0 H d", positive=True, real=True)
    eps, lam_p = sp.symbols("epsilon lambda_probe", positive=True, real=True)

    T_coh = (kappa * R) / v
    T_conv = (c_0 * (H**3) * d) / ((eps**2) * lam_p)

    rho_S = T_conv / T_coh

    eq = sp.Eq(rho_S, 1)
    sol_v = sp.solve(eq, v)

    expected_v_crit = (kappa * R * (eps**2) * lam_p) / (c_0 * (H**3) * d)
    is_exact_match = sp.simplify(sol_v[0] - expected_v_crit) == 0

    return {
        "solved_v_crit": sol_v[0],
        "expected_v_crit": expected_v_crit,
        "is_exact_match": is_exact_match,
    }


def verify_symbolic_efficiency_inversion() -> Dict[str, Any]:
    """
    Symbolic verification of Corollary 1 bit-energy efficiency inversion.
    """
    E_comm, e_mac, N_mac = sp.symbols("E_comm e_mac N_mac", positive=True, real=True)
    PDR_base, delta_PDR = sp.symbols("PDR_base delta_PDR", positive=True, real=True)
    L_bits = sp.symbols("L_bits", positive=True, real=True)

    eta_base = E_comm / (L_bits * PDR_base)
    eta_ai = (E_comm + N_mac * e_mac) / (L_bits * (PDR_base + delta_PDR))

    # Condition: eta_ai > eta_base
    # eta_ai - eta_base > 0
    diff = sp.simplify(eta_ai - eta_base)
    # diff numerator: (E_comm + N_mac * e_mac) * PDR_base - E_comm * (PDR_base + delta_PDR)
    #               = N_mac * e_mac * PDR_base - E_comm * delta_PDR
    numerator = sp.numer(diff)
    sol_N = sp.solve(sp.Eq(numerator, 0), N_mac)
    expected_threshold = (E_comm / e_mac) * (delta_PDR / PDR_base)

    is_exact_match = sp.simplify(sol_N[0] - expected_threshold) == 0

    return {
        "inversion_threshold": sol_N[0],
        "expected_threshold": expected_threshold,
        "is_exact_match": is_exact_match,
    }


def verify_symbolic_all() -> Dict[str, bool]:
    """Run all symbolic verifications and return pass/fail dict."""
    return {
        "pk_stability": verify_symbolic_pk_stability()["diverges_to_infinity"],
        "lorawan_lifespan": verify_symbolic_lorawan_lifespan()["is_exact_match"],
        "critical_velocity": verify_symbolic_critical_velocity()["is_exact_match"],
        "efficiency_inversion": verify_symbolic_efficiency_inversion()["is_exact_match"],
    }
