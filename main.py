import traceback
import sys
import os
import netsquid as n
import argparse

from squidasm.run.stack.run import run as run_simulation
from squidasm.util.util import create_complete_graph_network
from netsquid_netbuilder.modules.qlinks.perfect import PerfectQLinkConfig
from netsquid_netbuilder.modules.clinks.default import DefaultCLinkConfig
from netsquid_netbuilder.modules.qdevices.generic import GenericQDeviceConfig

from surface_code import SurfaceLayout
from coordinator import CoordinatorProgram
from dis_surface_mesure import ClusterNodeProgram

#n.set_qstate_formalism(n.QFormalism.STAB)

def main(error, prob):
    global_size    = 3
    nodes_per_side = 1

    layout_manager = SurfaceLayout(global_size, nodes_per_side)

    cluster_node_names = []
    for r in range(nodes_per_side):
        for c in range(nodes_per_side):
            cluster_node_names.append(f"node_{r}_{c}")

    coordinator_name = "coordinator"
    all_node_names   = cluster_node_names + [coordinator_name]

    # complete graph: every node can reach every other directly
    max_qubits_per_node = 400
    cfg = create_complete_graph_network(
        node_names=all_node_names,
        link_typ="perfect",
        link_cfg=PerfectQLinkConfig(state_delay=100),
        clink_typ="default",
        clink_cfg=DefaultCLinkConfig(delay=500),
        qdevice_typ="generic",
        qdevice_cfg=GenericQDeviceConfig(
            num_qubits=max_qubits_per_node,
            single_qubit_gate_depolar_prob=0.0,
            two_qubit_gate_depolar_prob=0.0,
        )
    )

    programs = {}

    for r in range(nodes_per_side):
        for c in range(nodes_per_side):
            node_id = f"node_{r}_{c}"
            programs[node_id] = ClusterNodeProgram(
                node_coords=(r, c),
                layout_manager=layout_manager,
                coordinator_name=coordinator_name,
                error = error,
                prob = prob
            )

    programs[coordinator_name] = CoordinatorProgram(
        layout_manager=layout_manager,
    )

    num_runs = 100
    print("Running Distributed Surface Code simulation...")
    print(f"Global grid   : {global_size}x{global_size} qubits")
    print(f"Cluster nodes : {len(cluster_node_names)} nodes ")
    print(f"Decoder       : local SVD compression + global OSD at coordinator")
    sys.stdout.flush()

    try:
        results = run_simulation(config=cfg, programs=programs, num_times=num_runs)

        parities = []
        for node_results in results:
            for res in node_results:
                if isinstance(res, tuple) and len(res) == 2:
                    parities.append(res[0])
                elif isinstance(res, int):
                    parities.append(res)
                    
        failures = sum(parities)
        successes = num_runs - failures
        accuracy = (successes / num_runs) * 100


        print(f"SIMULATION COMPLETE ({num_runs} runs)")
        print(f"Failures (Logical Error) : {failures}")
        print(f" Successes: {successes}")
        print(f"Accuracy: {accuracy:.2f}%")
        sys.stdout.flush()

    except Exception as e:
        print(f"\nError: {e}")
        traceback.print_exc(file=sys.stdout)
        sys.stdout.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "-e", "--error", 
        type=str, 
        default="identity", 
        choices=["identity", "hadamard","initialization","readout","cnot", "all"],
        help="Type of error (default: %(default)s)"
    )
    parser.add_argument(
        "-p", "--prob",
        type=float,
        default=0.01,
        help="Error probability (default: %(default)s)"
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    output_file_path = os.path.join(script_dir, 'output_iqpe.txt')

    with open(output_file_path, 'w') as f:
        original_stdout = sys.stdout
        sys.stdout = f
        try:
            main(args.error, args.prob)
            
            sim_time_ns = n.sim_time()
            sim_time_ms = sim_time_ns/1_000_000

            print(f"Execution time: {sim_time_ms} ms")
        finally:
            sys.stdout.flush()
            sys.stdout = original_stdout