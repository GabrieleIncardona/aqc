"""
Test minimale di isolamento del bug.

Obiettivo: verificare se, con SOLO il circuito di stabilizzazione del surface
code (nessun IQPE, nessun controlled-U, nessuna ancilla IQPE in gioco) e
prob=0, partendo da un blocco 5x5 di pQ tutti in |0>, la sindrome risulta
SEMPRE clean (come deve essere per costruzione fisica/algebrica).

Se questo script produce sindromi non-zero anche con prob=0, il bug è
isolato al circuito stabilizzatore stesso (o al simulatore), indipendente
da IQPE/controlled-U — confermando l'ipotesi.

Eseguire con: python3 -m squidasm.run.stack.run su questo programma, oppure
integrare via un main.py minimale analogo a quello del progetto originale,
con un solo nodo "node_0_0" (nodes_per_side=1) e nessun coordinator (qui
decodifichiamo banalmente: qualsiasi sindrome non-zero è già un fallimento
del test, senza bisogno di OSD/BP).
"""

import json
import random

from squidasm.sim.stack.program import Program, ProgramContext, ProgramMeta
from netqasm.sdk.qubit import Qubit

from surface_code import SurfaceLayout


class MinimalQECTestProgram(Program):
    """Singolo nodo, blocco 5x5, SOLO stabilizzazione. Nessun IQPE."""

    NUM_QEC_ROUNDS_TO_TEST = 6  # quante "coppie di round" testare in sequenza

    def __init__(self, layout_manager):
        self.layout_manager = layout_manager
        self.node_coords = (0, 0)

    @property
    def meta(self) -> ProgramMeta:
        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
        actual_rows = len(subgrid_data)
        actual_cols = len(subgrid_data[0]) if subgrid_data else 0
        actual_qubits = actual_rows * actual_cols
        return ProgramMeta(
            name="node_0_0",
            csockets=[],
            epr_sockets=[],
            max_qubits=actual_qubits + 5,
        )

    def run(self, context: ProgramContext):
        conn = context.connection
        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
        B_rows = len(subgrid_data)
        B_cols = len(subgrid_data[0]) if subgrid_data else 0

        qubit_roles = [[cell["role"] for cell in row] for row in subgrid_data]

        # ── Allocazione registro "target": tutti pQ in |0>, niente H ──────
        local_qubits = []
        for r in range(B_rows):
            row = []
            for c in range(B_cols):
                row.append(Qubit(conn))   # |0> di default
            local_qubits.append(row)
        yield from conn.flush()

        any_nonzero_syndrome_ever = False

        for test_round in range(self.NUM_QEC_ROUNDS_TO_TEST):
            print(f"\n=== Test round {test_round} ===")

            for sub_round in range(2):   # NUM_ROUNDS = 2, come nel codice originale
                # a) Re-allocate stabilizer ancillas (xQ/zQ)
                for r in range(B_rows):
                    for c in range(B_cols):
                        role = qubit_roles[r][c]
                        if role in ("xQ", "zQ"):
                            local_qubits[r][c] = Qubit(conn)   # fresh |0>

                # b) Local CNOT gates (stabilizer <-> pQ neighbours)
                for r in range(B_rows):
                    for c in range(B_cols):
                        role = qubit_roles[r][c]
                        if role not in ("xQ", "zQ"):
                            continue
                        stab = local_qubits[r][c]
                        if role == "xQ":
                            stab.H()
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = r + dr, c + dc
                            if (0 <= nr < B_rows and 0 <= nc < B_cols
                                    and qubit_roles[nr][nc] == "pQ"):
                                data = local_qubits[nr][nc]
                                if role == "xQ":
                                    data.cnot(stab)
                                else:
                                    stab.cnot(data)
                yield from conn.flush()

                # c) (no border protocol: single node, no neighbors)

                # d) Measure stabilizer ancillas
                round_syndrome = {}
                for r in range(B_rows):
                    for c in range(B_cols):
                        role = qubit_roles[r][c]
                        if role not in ("xQ", "zQ"):
                            continue
                        stab = local_qubits[r][c]
                        if role == "xQ":
                            stab.H()
                        m = stab.measure()
                        yield from conn.flush()
                        round_syndrome[(r, c)] = int(m)

                active = {k: v for k, v in round_syndrome.items() if v == 1}
                print(f"  Sub-round {sub_round} syndrome: "
                      f"{active if active else 'clean'}")
                if active:
                    any_nonzero_syndrome_ever = True

        print(f"\n=== RISULTATO TEST ===")
        print(f"Sindrome non-zero osservata in QUALCHE round? "
              f"{any_nonzero_syndrome_ever}")
        print("Atteso: False (dati sempre in |0>, nessun errore iniettato, "
              "nessun controlled-U applicato).")
        if any_nonzero_syndrome_ever:
            print(">>> BUG CONFERMATO: il circuito stabilizzatore produce "
                  "sindromi spurie anche su |0> puro senza rumore. <<<")
        else:
            print(">>> Il circuito stabilizzatore e' pulito in isolamento. "
                  "Il bug va cercato altrove (es. interazione con "
                  "controlled-U/feedback IQPE). <<<")

        yield from conn.flush()
        return {"any_nonzero_syndrome_ever": any_nonzero_syndrome_ever}
