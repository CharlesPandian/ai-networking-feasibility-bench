"""
Master Execution Script for Phase 2: Run all four SimPy discrete-event simulators
and export comprehensive results tables into results/tables/.
"""

import os
import sys
import time

from feasibility.simulators.lorawan_energy import sweep_lorawan_energy
from feasibility.simulators.mac_scheduler import sweep_mac_arrival_rates
from feasibility.simulators.dynamic_routing import sweep_routing_velocities
from feasibility.simulators.sdn_positive_control import sweep_sdn_workloads


def main():
    os.makedirs("results/tables", exist_ok=True)
    print("=" * 75)
    print("RUNNING ALL SIMPY DISCRETE-EVENT SIMULATORS (TIERS 1 - 4)")
    print("=" * 75)

    # 1. Tier 1: LoRaWAN Battery & Duty-Cycle
    t0 = time.time()
    print("\n[Tier 1 / Case Study A] Running LoRaWAN Energy & Duty-Cycle Simulation...")
    df_lora = sweep_lorawan_energy(output_csv="results/tables/lorawan_energy_summary.csv")
    print(f"  -> Generated {len(df_lora)} parameter configurations in {time.time() - t0:.2f}s")
    print("  -> Exported: results/tables/lorawan_energy_summary.csv")

    # 2. Tier 2: IIoT Edge Gateway MAC Queue
    t0 = time.time()
    print("\n[Tier 2 / Case Study B] Running IIoT Gateway M/G/1 MAC Queue Simulation...")
    df_mac = sweep_mac_arrival_rates(output_csv="results/tables/mac_scheduler_summary.csv")
    print(f"  -> Generated {len(df_mac)} arrival-rate configurations in {time.time() - t0:.2f}s")
    print("  -> Exported: results/tables/mac_scheduler_summary.csv")

    # 3. Tier 3: Mobile IoT / UAV Dynamic Routing
    t0 = time.time()
    print("\n[Tier 3 / Case Study C] Running Mobile IoT / UAV Dynamic Routing Simulation...")
    df_routing = sweep_routing_velocities(output_csv="results/tables/dynamic_routing_summary.csv")
    print(f"  -> Generated {len(df_routing)} velocity configurations in {time.time() - t0:.2f}s")
    print("  -> Exported: results/tables/dynamic_routing_summary.csv")

    # 4. Tier 4: Cloud SDN / O-RAN RIC Traffic Engineering (Positive Control)
    t0 = time.time()
    print("\n[Tier 4 / Case Study D] Running Cloud SDN / RIC Traffic Engineering Simulation...")
    df_sdn = sweep_sdn_workloads(output_csv="results/tables/sdn_positive_control_summary.csv")
    print(f"  -> Generated {len(df_sdn)} workload configurations in {time.time() - t0:.2f}s")
    print("  -> Exported: results/tables/sdn_positive_control_summary.csv")

    print("\n" + "=" * 75)
    print("ALL SIMULATION ENGINES SUCCESSFULLY COMPLETED AND EXPORTED TO results/tables/")
    print("=" * 75)


if __name__ == "__main__":
    main()
