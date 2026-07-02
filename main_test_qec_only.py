"""
Lancia il test minimale di isolamento: SOLO QEC sul registro a singolo nodo,
prob=0, nessun IQPE. Se vedi sindromi non-zero nell'output, il bug e'
confermato nel circuito stabilizzatore stesso.

Uso:
    python3 main_test_qec_only.py
"""
import sys
import netsquid as ns

from squidasm.run.stack.run import run as run_simulation
from squidasm.util.util import create_complete_graph_network
from netsquid_netbuilder.modules.qlinks.perfect import PerfectQLinkConfig
from netsquid_netbuilder.modules.clinks.default import DefaultCLinkConfig

from surface_code import SurfaceLayout
from test_qec_only import MinimalQECTestProgram

ns.set_qstate_formalism(ns.QFormalism.STAB)


def main():
    global_size = 5
    nodes_per_side = 1
    layout_manager = SurfaceLayout(global_size, nodes_per_side)

    node_names = ["node_0_0"]
    cfg = create_complete_graph_network(
        node_names=node_names,
        link_typ="perfect",
        link_cfg=PerfectQLinkConfig(state_delay=100),
        clink_typ="default",
        clink_cfg=DefaultCLinkConfig(delay=500),
        qdevice_typ="generic",
        qdevice_cfg={"num_qubits": 100},
    )

    programs = {"node_0_0": MinimalQECTestProgram(layout_manager=layout_manager)}

    num_runs = 10
    print(f"Lancio {num_runs} run del test QEC isolato (prob=0, no IQPE)...")
    results = run_simulation(config=cfg, programs=programs, num_times=num_runs)

    print("\n\n========== RIEPILOGO SU TUTTE LE RUN ==========")
    any_bug_run = []
    for i, node_results in enumerate(results):
        for res in node_results:
            if isinstance(res, dict):
                any_bug_run.append(res.get("any_nonzero_syndrome_ever", None))
    print("Per ogni run, sindrome spuria osservata?", any_bug_run)
    print(f"Run con almeno una sindrome spuria: {sum(1 for x in any_bug_run if x)}/{len(any_bug_run)}")


if __name__ == "__main__":
    main()
