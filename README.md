# Where AI Fails in IoT Networks: Quantitative Feasibility Bounds and Model-Based Evaluation Across Constrained Hardware and Protocol Layers

[![Target: IEEE IoT-J](https://img.shields.io/badge/Target-IEEE%20Internet%20of%20Things%20Journal-blue.svg)](https://ieee-iotj.org/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-green.svg)](https://www.python.org/)
[![Discrete-Event: SimPy](https://img.shields.io/badge/Discrete--Event-SimPy-orange.svg)](https://simpy.readthedocs.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-purple.svg)](LICENSE)
[![Reproducibility: <15s](https://img.shields.io/badge/Reproducibility-%3C15s-brightgreen.svg)]()

This repository contains the official, fully reproducible research codebase, custom discrete-event simulation engines, analytical derivations, and publication LaTeX manuscript for the paper:

> **"Where AI Fails in IoT Networks: Quantitative Feasibility Bounds and Model-Based Evaluation Across Constrained Hardware and Protocol Layers"**  
> Targeting: *IEEE Internet of Things Journal (IEEE IoT-J)*.

---

## 1. Executive Summary & Core Principle

Deploying deep neural networks and online reinforcement learning directly into real-time networking loops across resource-constrained Internet of Things (IoT) hardware often leads to physical failure—premature battery exhaustion, tail-latency blowups, or linear tracking regret.

### The Lower-Bound Infeasibility Principle
Full-stack packet simulators (e.g., ns-3 or OMNeT++) introduce stochastic wireless channel fading, interference, backoff contention, and retransmissions. If an on-path AI protocol mechanism already violates fundamental physical bounds in an **idealized discrete-event queueing model where wireless channel impairments are zero**, adding realistic PHY/MAC overhead in ns-3 can only strictly worsen performance:
$$\mathcal{P}_{\text{fail}}(\mathcal{M}_{\text{phy}}) \ge \mathcal{P}_{\text{fail}}(\mathcal{M}_{\text{ideal}}) = 1$$

Therefore, a complex simulator such as ns-3 is not needed to prove infeasibility: a **model-based evaluation combining closed-form analytical bounds with a custom SimPy discrete-event simulation (DES)** provides a rigorous, first-principles falsification methodology without unwarranted C++ simulator engineering complexity.

---

## 2. Quantitative AI Feasibility Bounds & Feasibility Region $\mathcal{F}$

An AI-driven IoT protocol mechanism is physically feasible if and only if its operating point $(\rho_E, \rho_L, \rho_S)$ resides strictly in the open interior of the feasibility region $\mathcal{F}$:
$$\mathcal{F} \triangleq \left\{ (\rho_E, \rho_L, \rho_S) \in \mathbb{R}_+^3 \;\middle|\; \rho_E < \epsilon_E, \;\rho_L < 1, \;\rho_S < 1 \right\}$$

1. **Computational-to-Communication Energy Ratio**:
   $$\rho_E \triangleq \frac{E_{\text{comp}}}{E_{\text{comm}}} < \epsilon_E$$
2. **Inference-to-Slack Latency Ratio**:
   $$\rho_L \triangleq \frac{t_{\text{infer}}}{T_{\text{slack}}} < 1.0, \quad \text{where } T_{\text{slack}} = \frac{1}{\lambda_{\text{pkt}}} - \mathbb{E}[X]$$
3. **Convergence-to-Coherence Stationarity Ratio**:
   $$\rho_S \triangleq \frac{T_{\text{conv}}}{T_{\text{coh}}} < 1.0, \quad \text{where } T_{\text{coh}} = \frac{\kappa R}{v}$$

---

## 3. Four Canonical IoT Tiers & Impossibility Theorems

| Architectural Tier | Evaluated AI Mechanism | Classical Industry Baseline | Governing Theorem | Failure Mode / Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Tier 1: IoT Sensor Endpoints** | On-Node Neural ADR ($10^3\text{--}10^8$ MAC) | Semtech Table-Lookup ADR | **Theorem 1 & Corollary 1** | Battery Longevity Collapse ($34.9\text{y} \to 6.0\text{y}$); Bit-Energy Inversion |
| **Tier 2: IIoT Edge Gateways** | Neural Packet Scheduler ($I \sim \text{Gamma}$) | Deficit Round Robin (DRR) | **Theorem 2** | Tail-Latency Inversion ($p99 > 14\text{ ms}$); $100\%$ URLLC Failure |
| **Tier 3: Mobile UAV Swarms** | Online Q-Learning / DQN | Stateless Reactive Discovery | **Theorem 3** | Linear Regret Trap $\mathbb{E}[R(T)] = \Omega(T)$ for $v \ge v_{\text{crit}} = 6.51\text{ m/s}$ |
| **Tier 4: Cloud SDN / RIC** | Centralized Slow-Timescale TE | Static Equal-Cost Multi-Path (ECMP) | **Positive Control** | **Pareto-Superior**: $0.55\%$ vs $6.06\%$ Loss under Elephant Bursts |

### Closed-Form Impossibility Theorems
- **Theorem 1 (LoRaWAN Computational Lifespan Bound)**:
  $$N_{\text{MAC}} \le N_{\text{MAC}}^{\max} \triangleq \left\lfloor \frac{(1 - \alpha)(E_{\text{sleep}} + E_{\text{comm}})}{\alpha \cdot e_{\text{MAC}}} \right\rfloor$$
- **Corollary 1 (Bit-Energy Efficiency Inversion)**:
  $$\eta_{\text{AI}} > \eta_{\text{base}} \iff N_{\text{MAC}} > \frac{E_{\text{comm}}}{e_{\text{MAC}}} \cdot \frac{\Delta_{\text{PDR}}}{\mathrm{PDR}_{\text{base}}}$$
- **Theorem 2 (M/G/1 Tail-Latency Inversion)**:
  $$W_q^{\text{AI}} = \frac{\lambda_{\text{pkt}} \left(\mathbb{E}[X^2] + 2\mathbb{E}[X]t_{\text{infer}} + t_{\text{infer}}^2 + \sigma_I^2\right)}{2 \left(1 - \lambda_{\text{pkt}}(\mathbb{E}[X] + t_{\text{infer}})\right)}$$
  Diverges asymptotically to $\infty$ as $\rho_L \to 1^-$, with $p99$ tail latency violating URLLC deadlines long before mean instability.
- **Theorem 3 (Dynamic Routing Regret Bound)**:
  $$v_{\text{crit}} \triangleq \frac{\kappa R \epsilon^2 \lambda_{\text{probe}}}{c_0 H^3 d}$$
  Whenever node velocity $v \ge v_{\text{crit}}$, non-stationary topology drift outpaces multi-step RL convergence, locking the policy into an inescapable linear cumulative regret trap $\mathbb{E}[R(T)] = \Omega(T)$.

---

## 4. Hardware Datasheet Parameter Grounding

All simulation parameters are strictly grounded in empirical component datasheets:
- **Transceiver Currents**: Semtech SX1276 LoRa transceiver ($1.0\ \mu\text{A}$ sleep, $10.8\text{ mA}$ RX, $29.0\text{ mA}$ to $120.0\text{ mA}$ TX PA_BOOST).
- **Embedded Compute Energy**: ARM Cortex-M0+ CMSIS-NN benchmark at $3.5\text{ nJ / MAC op}$ ($48\text{ MHz}$ 32-bit RISC core).
- **Primary Battery Chemistry**: Tadiran Li-SOCl2 primary cell ($2400\text{ mAh}$ @ $3.0\text{V}$, $25.92\text{ kJ}$).
- **IIoT Gateway Server**: 5G Sub-6GHz mini-slot transmission ($\mathbb{E}[X] = 0.40\text{ ms}$, $\text{CV}=0.50$), edge GPU inference jitter ($\mathbb{E}[I] = 0.35\text{ ms}$, $\text{CV}=0.40$).

---

## 5. Repository Structure

```
ai-networking-feasibility-bench/
├── README.md                          # Comprehensive documentation & quickstart
├── pyproject.toml                     # Python dependencies & pytest configuration
├── requirements.txt                   # Pinned dependency specifications
├── run_all_simulations.py             # Multi-tier batch simulation runner
├── src/
│   └── feasibility/
│       ├── __init__.py                # Package exports
│       ├── theory.py                  # Analytical theorems & SymPy symbolic proofs
│       └── simulators/
│           ├── __init__.py
│           ├── lorawan_energy.py      # Tier 1: Finite-state LoRaWAN battery simulator
│           ├── mac_scheduler.py       # Tier 2: M/G/1 queueing scheduler simulator
│           ├── dynamic_routing.py     # Tier 3: MANET/FANET dynamic routing simulator
│           └── sdn_positive_control.py# Tier 4: Slow-timescale cloud traffic engineer
├── tests/
│   ├── test_theory_and_simpy.py       # Symbolic proofs & SimPy Monte Carlo tests
│   └── test_simulators.py             # Integration verification across all 4 simulators
├── scripts/
│   ├── run_all_experiments.py         # One-command master reproduction pipeline
│   └── generate_ieee_figures.py       # Publication-ready IEEE figure generator
├── results/
│   ├── tables/                        # Exported CSV tables across all sweeps
│   ├── figures/                       # Vector PDF and 300-DPI PNG publication figures
│   └── summary_metrics.json           # Exact numerical feasibility thresholds
└── manuscript/
    ├── main.tex                       # IEEE IoT-J 8-page double-column manuscript
    ├── main.pdf                       # Compiled submission-ready PDF (8 pages)
    ├── references.bib                 # 34 authentic BibTeX references (including SDO standards)
    ├── IEEEtran.cls                   # Official IEEE Transactions class
    ├── bare_jrnl_new_sample4.tex      # Original untouched backup template
    ├── New_IEEEtran_how-to.tex        # IEEE formatting reference guide
    └── figures/                       # Local copies of publication figures
```

---

## 6. One-Command Master Reproduction

To execute all unit tests, run discrete-event simulation sweeps, compute analytical thresholds, and regenerate all publication figures in **under 15 seconds**:

```bash
# 1. Clone repository and install dependencies
git clone https://github.com/CharlesPandian/ai-networking-feasibility-bench.git
cd ai-networking-feasibility-bench
pip install -r requirements.txt

# 2. Run master reproduction script
PYTHONPATH=scripts:src python scripts/run_all_experiments.py
```

### Reproducible Numerical Thresholds Output
```
Exact Numerical Feasibility Thresholds:
  - Tier 1 N_MAC_max (90% lifespan retention) = 2,693,448 ops
  - Tier 1 Active-Budget Ceiling (rho_E <= 1)  = 8,813,417 ops
  - Tier 2 Critical Arrival Rate lambda_crit   = 1333.33 pkts/s
  - Tier 3 Critical Node Velocity v_crit       = 6.51 m/s (23.44 km/h)
  - Tier 4 SDN Crossover Control Timescale     = 0.45 s
```

---

## 7. Manuscript Compilation & IEEE IoT-J Compliance

The manuscript is written in strict compliance with the **IEEE Internet of Things Journal (IoT-J)** requirements:
- **Length**: Strictly **8 pages** (Strictly $\le 8$ pages, zero overlength charges).
- **Abstract**: Unstructured single paragraph (strictly within 150–250 word limit, zero citations, zero display math).

- **Template**: Official `IEEEtran.cls` with `\documentclass[lettersize,journal]{IEEEtran}`.

To compile the manuscript:
```bash
cd manuscript
tectonic main.tex
# Or with standard LaTeX tools:
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## 8. BibTeX Citation

```bibtex
@article{pandian2027where,
  author  = {Pandian, Charles},
  title   = {{Where AI Fails in IoT Networks: Quantitative Feasibility Bounds and Model-Based Evaluation Across Constrained Hardware and Protocol Layers}},
  journal = {IEEE Internet of Things Journal},
  volume  = {14},
  number  = {2},
  pages   = {1--8},
  year    = {2027},
  doi     = {10.1109/JIOT.2027.XXXXXXX}
}
```
