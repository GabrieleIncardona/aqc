import json
import random
import time as t

import numpy as np
from netqasm.sdk.qubit import Qubit
from squidasm.sim.stack.program import Program, ProgramContext, ProgramMeta


class ClusterNodeProgram(Program):
    ENERGY_THRESHOLD = 0.98  # fraction of total energy to retain in SVD dimensionality reduction
    NUM_ROUNDS = 2            # number of stabilizer measurement rounds (for spacetime decoding)
    BP_ALPHA = 0.75           # Min-Sum scaling factor
    BP_MAX_ITER = 20          # max BP iterations

    def __init__(
        self,
        node_coords: tuple,
        layout_manager,
        error,
        prob,
        coordinator_name: str = "coordinator",
        num_bits_fase: int = 3,
    ):
        self.node_coords = node_coords
        self.layout_manager = layout_manager
        self.coordinator_name = coordinator_name
        self.error = error
        self.NOISE_PROBABILITY = prob       # probability of error on each data qubit
        self.num_bits_fase = num_bits_fase  # number of IQPE phase bits → num_qec_rounds = num_bits_fase

        r, c = node_coords
        N = layout_manager.nodes_per_side
        self.neighbors = []
        # Calculate the neighbouring nodes in the 2D grid (up to 4: up, down, left, right)
        if r > 0:
            self.neighbors.append(f"node_{r - 1}_{c}")
        if r < N - 1:
            self.neighbors.append(f"node_{r + 1}_{c}")
        if c > 0:
            self.neighbors.append(f"node_{r}_{c - 1}")
        if c < N - 1:
            self.neighbors.append(f"node_{r}_{c + 1}")

    @property
    def meta(self) -> ProgramMeta:
        B = self.layout_manager.block_size
        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
        actual_rows = len(subgrid_data)
        actual_cols = len(subgrid_data[0]) if subgrid_data else B
        actual_qubits = actual_rows * actual_cols
        border_eprs = max(actual_rows, actual_cols)
        # node (0, 0) also runs IQPE: a couple of transient ancillas for the
        # kickback (IQPE ancilla + logical-Z parity ancilla)
        iqpe_qubits = 2 if self.node_coords == (0, 0) else 0
        return ProgramMeta(
            name=f"node_{self.node_coords[0]}_{self.node_coords[1]}",
            csockets=self.neighbors + [self.coordinator_name],
            epr_sockets=self.neighbors,
            max_qubits=actual_qubits + border_eprs + iqpe_qubits,
        )

    # ------------------------------------------------------------------ #
    #  Run                                                                 #
    # ------------------------------------------------------------------ #
    def run(self, context: ProgramContext):
        conn = context.connection
        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
        self.B_rows = len(subgrid_data)
        self.B_cols = len(subgrid_data[0]) if subgrid_data else self.layout_manager.block_size

        self.injected_X_errors = set()
        self.injected_Z_errors = set()
        self.applied_X_corrections = set()
        self.applied_Z_corrections = set()

        self.errors = set()
        if self.error == "all":
            self.errors = {"identity", "hadamard", "initialization", "readout", "cnot"}
        else:
            self.errors = {self.error}

        r_node, c_node = self.node_coords
        no_physical_errors = (self.NOISE_PROBABILITY == 0.0)

        self.phi = 0.25  # target phase to estimate

        # ══════════════════════════════════════════════════════════════════
        #  Allocate qubit roles
        # ══════════════════════════════════════════════════════════════════
        self.qubit_roles = []
        for row in subgrid_data:
            self.qubit_roles.append([cell["role"] for cell in row])

        # Logical operators of this checkerboard layout: the column-0 data
        # qubits form a valid logical-X string (even overlap with every
        # Z-stabilizer support), and the row-0 data qubits form the dual
        # logical-Z string Z_L. This is the quantity the IQPE kickback
        # reads out, see _apply_controlled_U_logical.
        zL_string = [(0, c) for c in range(self.B_cols) if self.qubit_roles[0][c] == "pQ"]

        # ── Helpers ────────────────────────────────────────────────────────

        def _alloc_target_register():
            """Prepare the surface-code data register in the logical state |1_L>.

            Every data qubit starts in |0>; the column-0 data qubits are
            then flipped with X, applying the logical-X string for this
            layout (see the zL_string definition above).
            """
            grid = []
            for r in range(self.B_rows):
                row = []
                for c in range(self.B_cols):
                    if self.qubit_roles[r][c] == "pQ":
                        q = Qubit(conn)   # |0⟩ by default
                        row.append(q)
                    else:
                        row.append(None)
                grid.append(row)

            # logical-X string: column 0, on nodes that own global column 0
            if self.node_coords[1] == 0:
                for r in range(self.B_rows):
                    if self.qubit_roles[r][0] == "pQ":
                        grid[r][0].X()

            return grid

        def _calibrate_grid():
            """Settle the data register onto a definite codeword before IQPE begins.

            The freshly-prepared product state is not yet an eigenstate of
            the X-stabilizers, so a single noiseless measurement round is
            required to project it onto one. The eigenvalue of Z_L is
            unaffected by this projection, since a logical operator
            commutes with every stabilizer by construction.
            """
            dummy = {}
            yield from _run_stabilizer_subround_target(-1, "zQ", dummy)
            yield from _run_stabilizer_subround_target(-1, "xQ", dummy)

        def _apply_controlled_U_logical(exponent, iqpe_ancilla):
            """Apply the Controlled-U^exponent phase kickback against the
            logical value encoded by the grid, rather than against a
            single physical qubit.

            Z_L (the product of Z over zL_string) commutes with every
            stabilizer by construction, so it can be read out without
            back-action on the grid.

            The eigenvalue of Z_L is first transferred onto a fresh
            ancilla p, via a CNOT from each zL_string qubit (as CONTROL)
            into p (as TARGET) - the same non-disturbing direction used
            for the Z-stabilizers. The usual CRz(θ) sandwich is then
            applied between iqpe_ancilla and p, after which the parity
            extraction is undone (the same CNOTs, applied again) so the
            grid is left exactly as it was found.
            """
            d = self.num_bits_fase + 3
            modulus = 2 ** (d + 1)
            n = int(round(2 * self.phi * exponent * (2 ** d))) % modulus
            n_neg = (-n) % modulus

            p = Qubit(conn)  # |0>, will hold the Z_L parity

            for (r, c) in zL_string:
                self._noise_cnot(self.local_qubits_target[r][c], p, (r, c), None)

            self._noise_cnot(iqpe_ancilla, p, None, None)
            p.rot_Z(n=n_neg, d=d)
            self._noise_cnot(iqpe_ancilla, p, None, None)
            p.rot_Z(n=n, d=d)

            for (r, c) in zL_string:
                self._noise_cnot(self.local_qubits_target[r][c], p, (r, c), None)
            p.measure()  # parity ancilla is discarded; the grid is unaffected

        def _apply_feedback_rotation(bit_idx, phase_bits_so_far, iqpe_ancilla):
            """Apply the IQPE feedback correction: subtract the phase
            contribution already determined by the previously measured
            bits before reading out the next one."""
            d = self.num_bits_fase + 3  # must match _apply_controlled_U_logical
            modulus = 2 ** (d + 1)

            frac = 0.0
            for j, b in enumerate(phase_bits_so_far):
                if b:
                    frac += b / (2 ** (bit_idx - j + 1))
            n_raw = int(round(-2 * frac * (2 ** d)))
            n_pos = n_raw % modulus

            iqpe_ancilla.rot_Z(n=n_pos, d=d)

        def _measure_iqpe_ancilla(iqpe_ancilla):
            iqpe_ancilla.H()
            outcome = iqpe_ancilla.measure()
            yield from conn.flush()
            return int(outcome)

        def _run_stabilizer_subround_target(round_idx, role, round_syndrome):
            """One stabilizer sub-round on the TARGET register."""

            # a) Allocate fresh ancillas for this stabilizer type
            stab_ancillas = {}
            for r in range(self.B_rows):
                for c in range(self.B_cols):
                    if self.qubit_roles[r][c] != role:
                        continue
                    ancilla = Qubit(conn)
                    if (
                        self.error in ("initialization", "all")
                        and random.random() < self.NOISE_PROBABILITY
                        and round_idx == 1
                    ):
                        ancilla.X()
                    if role == "xQ":
                        ancilla.H()
                    stab_ancillas[(r, c)] = ancilla

            # b) Local CNOTs with neighbouring data qubits
            for r in range(self.B_rows):
                for c in range(self.B_cols):
                    if self.qubit_roles[r][c] != role:
                        continue
                    ancilla = stab_ancillas[(r, c)]
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = r + dr, c + dc
                        if (
                            0 <= nr < self.B_rows
                            and 0 <= nc < self.B_cols
                            and self.qubit_roles[nr][nc] == "pQ"
                        ):
                            data = self.local_qubits_target[nr][nc]
                            if role == "xQ":
                                # X-stabilizer: ancilla |+⟩ is CONTROL, data is TARGET.
                                self._noise_cnot(ancilla, data, (r, c), (nr, nc), round_idx)
                            else:
                                # Z-stabilizer: data is CONTROL, ancilla |0⟩ is TARGET.
                                self._noise_cnot(data, ancilla, (nr, nc), (r, c), round_idx)
            yield from conn.flush()

            # c) Border TeleGate, restricted to this stabilizer type
            yield from self._teleported_cnot_borders(
                context,
                stab_ancillas=stab_ancillas,
                round_idx=round_idx,
                only_stab=role,
            )

            # d) Measure the ancillas of this type
            for r in range(self.B_rows):
                for c in range(self.B_cols):
                    if self.qubit_roles[r][c] != role:
                        continue
                    ancilla = stab_ancillas[(r, c)]
                    if role == "xQ":
                        ancilla.H()  # rotate to X basis before measuring
                    m = ancilla.measure()
                    yield from conn.flush()
                    if (
                        self.error in ("readout", "all")
                        and random.random() < self.NOISE_PROBABILITY
                        and round_idx == 1
                    ):
                        m = 1 - m
                        print(f"[{self.node_coords}] Error flip at: ({r}, {c})")
                    round_syndrome[(r, c)] = int(m)

        def _one_qec_pair_target():
            """Run NUM_ROUNDS rounds of stabilizer measurements on the target register."""
            all_round_syndromes = []

            for round_idx in range(self.NUM_ROUNDS):
                # Apply noise only before the second round
                if round_idx == 1:
                    for error in self.errors:
                        match error:
                            case "identity":
                                for r in range(self.B_rows):
                                    for c in range(self.B_cols):
                                        if (
                                            self.qubit_roles[r][c] == "pQ"
                                            and random.random() < self.NOISE_PROBABILITY
                                        ):
                                            self.local_qubits_target[r][c].X()
                                            self.injected_X_errors.add((r, c))
                                print(
                                    f"[{self.node_coords}] Noise: "
                                    f"{len(self.injected_X_errors) if self.injected_X_errors else 'none'}"
                                )
                            case "hadamard":
                                for r in range(self.B_rows):
                                    for c in range(self.B_cols):
                                        if self.qubit_roles[r][c] == "pQ":
                                            self._noisy_H(self.local_qubits_target[r][c], r, c)
                                            self._noisy_H(self.local_qubits_target[r][c], r, c)
                            case "initialization":
                                print(
                                    f"[{self.node_coords}] initialization error: "
                                    "simulating by flipping ancilla measurements in round 2."
                                )
                            case "readout":
                                print(
                                    f"[{self.node_coords}] readout error: "
                                    f"simulating by flipping ancilla measurements in round 2 "
                                    f"with probability {self.NOISE_PROBABILITY}."
                                )
                            case "cnot":
                                print(
                                    f"[{self.node_coords}] CNOT error: simulating by applying "
                                    "a random Pauli error with probability "
                                    f"{self.NOISE_PROBABILITY}."
                                )
                            case "none":
                                print(f"[{self.node_coords}] Noise: none")
                            case _:
                                print(
                                    f"[{self.node_coords}] WARNING: Unknown error type "
                                    f"'{self.error}'. Skipping noise."
                                )

                round_syndrome = {}
                # Z sub-round first, then X sub-round
                yield from _run_stabilizer_subround_target(round_idx, "zQ", round_syndrome)
                yield from _run_stabilizer_subround_target(round_idx, "xQ", round_syndrome)

                all_round_syndromes.append(round_syndrome)
                active = {k: v for k, v in round_syndrome.items() if v == 1}
                print(
                    f"[{self.node_coords}] Round {round_idx + 1} syndrome: "
                    f"{active if active else 'clean'}"
                )

            s1, s2 = all_round_syndromes[0], all_round_syndromes[1]
            all_pos = set(s1.keys()) | set(s2.keys())
            self.ancilla_measurements = {
                pos: s1.get(pos, 0) ^ s2.get(pos, 0) for pos in all_pos
            }
            active_f = {k: v for k, v in self.ancilla_measurements.items() if v == 1}
            print(
                f"[{self.node_coords}] Spacetime syndrome (XOR): "
                f"{active_f if active_f else 'clean'}"
            )

        # ══════════════════════════════════════════════════════════════════
        #  IQPE main loop  (num_bits_fase bits, MSB first)
        # ══════════════════════════════════════════════════════════════════
        self.cnot_count = 0
        total_decoding_time = 0.0
        phase_bits_list = []

        # the surface-code register persists for the whole run; IQPE reads
        # its logical value at every bit, so it is calibrated up front
        self.local_qubits_target = _alloc_target_register()
        yield from _calibrate_grid()

        qec_round_global = 0

        for bit_idx in range(self.num_bits_fase):
            k = self.num_bits_fase - 1 - bit_idx  # MSB first → largest exponent first
            exponent = 2 ** k

            print(f"\n[{self.node_coords}] === IQPE bit {bit_idx} (k={k}, U^{exponent}) ===")

            # node (0, 0) is the only one estimating a phase bit
            if c_node == 0 and r_node == 0:
                iqpe_ancilla = Qubit(conn)
                iqpe_ancilla.H()
                yield from conn.flush()

                if phase_bits_list:
                    _apply_feedback_rotation(bit_idx, phase_bits_list, iqpe_ancilla)
                    yield from conn.flush()

                _apply_controlled_U_logical(exponent, iqpe_ancilla)
                yield from conn.flush()

                parity = yield from _measure_iqpe_ancilla(iqpe_ancilla)
                phase_bits_list.append(parity)
                print(f"[{self.node_coords}] Phase bit {bit_idx} = {parity}")

            # QEC round on the grid: this is what protects the logical value
            # the next kickback will read
            print(
                f"[{self.node_coords}] --- QEC round {qec_round_global} "
                f"(bit {bit_idx}, stabilize) ---"
            )
            yield from _one_qec_pair_target()

            t_start = t.time()
            payload_X, payload_Z = self._build_svd_payloads()
            corr_X, corr_Z = yield from self._communicate_with_coordinator(
                context, payload_X, payload_Z
            )
            t_end = t.time()
            total_decoding_time += t_end - t_start
            qec_round_global += 1

            if not no_physical_errors:
                self._apply_corrections(corr_X, gate="X")
                self._apply_corrections(corr_Z, gate="Z")
            yield from conn.flush()

            self.applied_X_corrections = set()
            self.applied_Z_corrections = set()

        # ── Send results to coordinator ─────────────────────────────────────
        # Protocol (3 messages per node, coordinator must match exactly):
        #   1. phase bits  → JSON list (c_node==0) or JSON -1 (others)
        #   2. cnot_count  → JSON int
        #   3. decod_time  → JSON float
        yield from self._send_phase_bits(context, phase_bits_list)
        yield from conn.flush()

        context.csockets[self.coordinator_name].send(json.dumps(self.cnot_count))
        yield from conn.flush()

        context.csockets[self.coordinator_name].send(json.dumps(total_decoding_time))
        yield from conn.flush()

    # ------------------------------------------------------------------ #
    #  One stabilizer sub-round — TeleGate border protocol (shared)        #
    # ------------------------------------------------------------------ #
    def _teleported_cnot_borders(
        self, context, stab_ancillas=None, round_idx=None, only_stab=None
    ):
        if self.neighbors == []:
            return set(), set(), set()

        r_node, c_node = self.node_coords
        N = self.layout_manager.nodes_per_side
        B = self.layout_manager.block_size
        round_z = set()
        round_x = set()
        round_tf = set()

        for c in range(N - 1):
            if c_node == c:
                z_set, x_set, tf_set = yield from self._run_border_direction(
                    context,
                    neighbor=f"node_{r_node}_{c_node + 1}",
                    is_ancilla_side=True,
                    axis="col",
                    local_fixed=self.B_cols - 1,
                    border_len=self.B_rows,
                    round_idx=round_idx,
                    only_stab=only_stab,
                    stab_ancillas=stab_ancillas,
                )
                round_z ^= z_set
                round_x ^= x_set
                round_tf ^= tf_set
            elif c_node == c + 1:
                z_set, x_set, tf_set = yield from self._run_border_direction(
                    context,
                    neighbor=f"node_{r_node}_{c_node - 1}",
                    is_ancilla_side=False,
                    axis="col",
                    local_fixed=0,
                    border_len=self.B_rows,
                    round_idx=round_idx,
                    only_stab=only_stab,
                    stab_ancillas=stab_ancillas,
                )
                round_z ^= z_set
                round_x ^= x_set
                round_tf ^= tf_set

        for r in range(N - 1):
            if r_node == r:
                z_set, x_set, tf_set = yield from self._run_border_direction(
                    context,
                    neighbor=f"node_{r_node + 1}_{c_node}",
                    is_ancilla_side=True,
                    axis="row",
                    local_fixed=self.B_rows - 1,
                    border_len=self.B_cols,
                    round_idx=round_idx,
                    only_stab=only_stab,
                    stab_ancillas=stab_ancillas,
                )
                round_z ^= z_set
                round_x ^= x_set
                round_tf ^= tf_set
            elif r_node == r + 1:
                z_set, x_set, tf_set = yield from self._run_border_direction(
                    context,
                    neighbor=f"node_{r_node - 1}_{c_node}",
                    is_ancilla_side=False,
                    axis="row",
                    local_fixed=0,
                    border_len=self.B_cols,
                    round_idx=round_idx,
                    only_stab=only_stab,
                    stab_ancillas=stab_ancillas,
                )
                round_z ^= z_set
                round_x ^= x_set
                round_tf ^= tf_set

        return round_z, round_x, round_tf

    def _run_border_direction(
        self,
        context,
        *,
        neighbor: str,
        is_ancilla_side: bool,
        axis: str,
        local_fixed: int,
        border_len: int = None,
        round_idx=None,
        only_stab=None,
        stab_ancillas=None,
    ):
        """
        TeleGate Cat-Ent/Cat-DisEnt protocol — per-qubit role detection.

        For each border position we determine the interaction type:
          - LOCAL qubit is ancilla (xQ/zQ) AND remote qubit is pQ  → local is ANCILLA side
          - LOCAL qubit is pQ AND remote qubit is ancilla (xQ/zQ)  → local is DATA side
          - Any other combination                                   → skip

        Protocol for CNOT(data → ancilla) — X stabilizer (xQ):
          ANCILLA side:
            Cat-Ent:    CNOT(anc→eA), meas eA in Z, send m_A
            Cat-DisEnt: recv m_B, Z^m_B on anc
          DATA side:
            Cat-Ent:    recv m_A, X^m_A on eB, CNOT(data→eB), meas eB in X, send m_B

        Protocol for CNOT(ancilla → data) — Z stabilizer (zQ):
          ANCILLA side:
            Cat-Ent:    recv m_B, X^m_B on eA, CNOT(eA→anc), meas eA in X, send m_A
          DATA side:
            Cat-Ent:    CNOT(data→eB), meas eB in Z, send m_B
            Cat-DisEnt: recv m_A, Z^m_A on data
        """
        conn = context.connection
        border_len = border_len if border_len is not None else (
            self.B_rows if axis == "col" else self.B_cols
        )
        csock = context.csockets[neighbor]
        epr_sock = context.epr_sockets[neighbor]
        z_applied = set()
        x_applied = set()
        tele_flip = set()

        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)

        for idx in range(border_len):
            r_loc, c_loc = (idx, local_fixed) if axis == "col" else (local_fixed, idx)
            r_glob, c_glob = subgrid_data[r_loc][c_loc]["global_pos"]
            local_role = self.qubit_roles[r_loc][c_loc]

            # Compute the global position of the remote neighbour across the boundary
            if axis == "col":
                dc = 1 if local_fixed != 0 else -1
                nr_glob, nc_glob = r_glob, c_glob + dc
            else:
                dr = 1 if local_fixed != 0 else -1
                nr_glob, nc_glob = r_glob + dr, c_glob

            remote_role = self.layout_manager.get_qubit_role(nr_glob, nc_glob)

            # Determine per-qubit interaction type
            if local_role in ("xQ", "zQ") and remote_role == "pQ":
                local_is_ancilla = True
                stab_type = local_role
            elif local_role == "pQ" and remote_role in ("xQ", "zQ"):
                local_is_ancilla = False
                stab_type = remote_role
            else:
                # Neither useful pair (pQ-pQ or anc-anc) — skip symmetrically, no messaging.
                continue

            # Restrict to the requested stabilizer type.
            # Both nodes compute the same stab_type so they skip symmetrically.
            if only_stab is not None and stab_type != only_stab:
                continue

            # ── Ancilla side ────────────────────────────────────────────────
            if local_is_ancilla:
                # Retrieve the active ancilla for this position
                ancilla = stab_ancillas[(r_loc, c_loc)]
                csock.send(stab_type)
                yield from conn.flush()

                eA = epr_sock.create_keep()[0]
                yield from conn.flush()

                if stab_type == "xQ":
                    # CNOT(data→ancilla): ancilla is TARGET
                    # Cat-Ent A:    CNOT(anc→eA), meas eA in Z, send m_A
                    # Cat-DisEnt A: recv m_B, Z^m_B on anc
                    self._noise_cnot(ancilla, eA, (r_loc, c_loc), None, round_idx)
                    m_A = eA.measure()
                    yield from conn.flush()
                    csock.send(str(int(m_A)))
                    yield from conn.flush()
                    m_B = int((yield from csock.recv()))
                    if m_B == 1:
                        # Byproduct correction: apply and do NOT flag tele_flip
                        # (would double-correct and corrupt the syndrome).
                        ancilla.Z()

                else:  # stab_type == "zQ": CNOT(ancilla→data), ancilla is CONTROL
                    # Cat-Ent A: recv m_B, X^m_B on eA, CNOT(eA→anc), meas eA in X, send m_A
                    m_B = int((yield from csock.recv()))
                    if m_B == 1:
                        eA.X()
                    self._noise_cnot(eA, ancilla, None, (r_loc, c_loc), round_idx)
                    eA.H()
                    m_A = eA.measure()
                    yield from conn.flush()
                    csock.send(str(int(m_A)))
                    yield from conn.flush()

            # ── Data side ───────────────────────────────────────────────────
            else:
                signal = yield from csock.recv()  # "xQ" or "zQ"

                eB = epr_sock.recv_keep()[0]
                yield from conn.flush()
                data = self.local_qubits_target[r_loc][c_loc]

                if signal == "xQ":
                    # CNOT(data→ancilla): data is CONTROL
                    # Cat-Ent B: recv m_A, X^m_A on eB, CNOT(data→eB), meas eB in X, send m_B
                    m_A = int((yield from csock.recv()))
                    if m_A == 1:
                        eB.X()
                    # data is CONTROL, eB is TARGET — correct direction
                    self._noise_cnot(data, eB, (r_loc, c_loc), None, round_idx)
                    eB.H()
                    m_B = eB.measure()
                    yield from conn.flush()
                    csock.send(str(int(m_B)))
                    yield from conn.flush()

                else:  # signal == "zQ": CNOT(ancilla→data), data is TARGET
                    # Cat-Ent B:    CNOT(data→eB), meas eB in Z, send m_B
                    # Cat-DisEnt B: recv m_A, Z^m_A on data
                    self._noise_cnot(data, eB, (r_loc, c_loc), None, round_idx)
                    m_B = eB.measure()
                    yield from conn.flush()
                    csock.send(str(int(m_B)))
                    yield from conn.flush()
                    m_A = int((yield from csock.recv()))
                    if m_A == 1:
                        # Byproduct correction: apply and do NOT record in z_applied
                        # (would inject the random m_A outcome into the X-stabilizer syndrome).
                        data.Z()

        return z_applied, x_applied, tele_flip

    # ------------------------------------------------------------------ #
    #  BP decoder                                                          #
    # ------------------------------------------------------------------ #
    def _bp_local(self, H: np.ndarray, s: np.ndarray,
                  noise_prob: float = None) -> np.ndarray:
        """Scaled Min-Sum BP on GF(2). Returns best hard-decision error estimate.

        noise_prob overrides self.NOISE_PROBABILITY for the channel LLR.
        Pass a small positive fallback (e.g. 0.1) when NOISE_PROBABILITY == 0
        to avoid infinite LLR.
        """
        m, n = H.shape
        p = noise_prob if noise_prob is not None else self.NOISE_PROBABILITY
        p_safe = np.clip(p, 1e-10, 1 - 1e-10)
        ch_llr = np.full(n, np.log((1.0 - p_safe) / p_safe))
        msg_v2c = np.zeros((m, n))
        msg_c2v = np.zeros((m, n))
        e_hat = np.zeros(n, dtype=int)
        for _ in range(self.BP_MAX_ITER):
            for i in range(m):
                neighbors = np.where(H[i] == 1)[0]
                for j in neighbors:
                    others = neighbors[neighbors != j]
                    if len(others) == 0:
                        msg_c2v[i, j] = 0.0
                        continue
                    sign = 1
                    for k in others:
                        sign *= -1 if msg_v2c[i, k] < 0 else 1
                    if s[i] == 1:
                        sign *= -1
                    magnitude = self.BP_ALPHA * float(np.min(np.abs(msg_v2c[i, others])))
                    msg_c2v[i, j] = sign * magnitude
            for j in range(n):
                neighbors = np.where(H[:, j] == 1)[0]
                total = ch_llr[j] + float(np.sum(msg_c2v[neighbors, j]))
                for i in neighbors:
                    msg_v2c[i, j] = total - msg_c2v[i, j]
            llr_total = ch_llr + msg_c2v.sum(axis=0)
            e_hat = (llr_total < 0).astype(int)
            if np.all((H @ e_hat) % 2 == s):
                return e_hat
        return e_hat

    # ------------------------------------------------------------------ #
    #  SVD payload                                                         #
    # ------------------------------------------------------------------ #
    def _build_local_system(self) -> tuple:
        """Build the parity-check system for this node.

        xQ ancillas implement X stabilizers and detect Z errors.
        zQ ancillas implement Z stabilizers and detect X errors.
        """
        B = self.layout_manager.block_size
        r_node, c_node = self.node_coords
        d_pos = []    # positions of data qubits (pQ)
        zq_pos = []   # positions of zQ ancillas (detect X errors)
        xq_pos = []   # positions of xQ ancillas (detect Z errors)

        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
        actual_rows = len(subgrid_data)
        actual_cols = len(subgrid_data[0]) if subgrid_data else B

        for r in range(actual_rows):
            for c in range(actual_cols):
                gr, gc = subgrid_data[r][c]["global_pos"]
                role = self.qubit_roles[r][c]
                if role == "pQ":
                    d_pos.append((gr, gc))
                elif role == "zQ":
                    zq_pos.append((gr, gc))
                elif role == "xQ":
                    xq_pos.append((gr, gc))

        n = len(d_pos)

        def _make_H_and_s(anc_pos):
            H_block = np.zeros((len(anc_pos), n), dtype=int)
            for i, (ar, ac) in enumerate(anc_pos):
                for j, (dr, dc) in enumerate(d_pos):
                    if abs(ar - dr) + abs(ac - dc) == 1:
                        H_block[i, j] = 1

            def _global_to_local(gr, gc):
                for ri in range(actual_rows):
                    for ci in range(actual_cols):
                        if subgrid_data[ri][ci]["global_pos"] == (gr, gc):
                            return (ri, ci)
                return None

            s_block = np.array(
                [self.ancilla_measurements.get(_global_to_local(p[0], p[1]), 0)
                 for p in anc_pos],
                dtype=int,
            )

            # the .get(..., 0) above silently zeroes out anything that fails
            # to map back to a local key, so warn here instead of hiding it
            for p in anc_pos:
                local_key = _global_to_local(p[0], p[1])
                if local_key is None:
                    print(
                        f"[{self.node_coords}] WARNING _build_local_system: "
                        f"global ancilla pos {p} not found in subgrid_data — "
                        f"syndrome entry forced to 0."
                    )
                elif local_key not in self.ancilla_measurements:
                    print(
                        f"[{self.node_coords}] DEBUG _build_local_system: "
                        f"local key {local_key} (global {p}) absent from "
                        f"ancilla_measurements — defaulting to 0."
                    )

            # Remove rows with all zeros (border ancillas with no local data neighbours)
            nonzero_rows = H_block.sum(axis=1) > 0
            H_block = H_block[nonzero_rows]
            s_block = s_block[nonzero_rows]
            return H_block, s_block

        H_Z, s_Z = _make_H_and_s(zq_pos)  # Z stabilizers → X error detection
        H_X, s_X = _make_H_and_s(xq_pos)  # X stabilizers → Z error detection
        return H_Z, s_Z, H_X, s_X, d_pos

    def _build_svd_payloads(self, energy_threshold=None):
        if energy_threshold is None:
            energy_threshold = self.ENERGY_THRESHOLD

        H_Z, s_Z, H_X, s_X, data_pos = self._build_local_system()

        is_measurement_only = (self.NOISE_PROBABILITY == 0.0)
        BP_FALLBACK_PROB = 0.1
        bp_noise_prob = self.NOISE_PROBABILITY if self.NOISE_PROBABILITY > 0 else BP_FALLBACK_PROB

        def _make_payload(H, s, error_type):
            if H.size == 0 or not np.any(s):
                return {
                    "active": False,
                    "node_id": list(self.node_coords),
                    "error_type": error_type,
                    "data_positions": [list(p) for p in data_pos],
                    "bp_corrections": [],
                }

            # At prob=0 any syndrome is a measurement artefact — skip corrections
            if is_measurement_only:
                return {
                    "active": False,
                    "node_id": list(self.node_coords),
                    "error_type": error_type,
                    "data_positions": [list(p) for p in data_pos],
                    "bp_corrections": [],
                }

            # 1. Run local BP with a finite channel LLR
            e_bp = self._bp_local(H, s, noise_prob=bp_noise_prob)
            s_residual = (s + H @ e_bp) % 2
            bp_corrections = [list(data_pos[j]) for j in range(len(e_bp)) if e_bp[j] == 1]

            if not np.any(s_residual):
                return {
                    "active": False,
                    "node_id": list(self.node_coords),
                    "error_type": error_type,
                    "data_positions": [list(p) for p in data_pos],
                    "bp_corrections": bp_corrections,
                }

            # 2. BP did not converge — SVD on residual
            m_h, n_h = H.shape
            U, sigma, Vt = np.linalg.svd(H.astype(float), full_matrices=False)
            total_energy = np.sum(sigma ** 2)
            max_k = min(m_h, n_h)
            if total_energy > 1e-10:
                cumulative = np.cumsum(sigma ** 2)
                k = min(
                    int(np.searchsorted(cumulative, energy_threshold * total_energy) + 1),
                    max_k,
                )
            else:
                k = max_k

            energy_retained = (
                np.cumsum(sigma ** 2)[k - 1] / total_energy if total_energy > 1e-10 else 1.0
            )
            print(
                f"[{self.node_coords}] Local SVD ({error_type}): k={k}/{n_h} "
                f"({energy_retained:.2%} energy retained)"
            )

            U_k = U[:, :k]
            Sig_k = np.diag(sigma[:k])
            H_reduced = U_k @ Sig_k   # (m, k) real-valued
            V_k = Vt[:k, :].T         # (n, k)

            r_node, c_node = self.node_coords
            B = self.layout_manager.block_size
            return {
                "active": True,
                "node_id": list(self.node_coords),
                "error_type": error_type,
                "H_reduced": H_reduced.tolist(),
                "V_k": V_k.tolist(),
                "s": s_residual.tolist(),
                "k": k,
                "data_positions": [list(p) for p in data_pos],
                "global_offset": [r_node * B, c_node * B],
                "bp_corrections": bp_corrections,
                "llr": (U_k @ Sig_k @ Vt[:k, :]).diagonal().tolist() if k <= n_h else [],
            }

        return _make_payload(H_Z, s_Z, "X"), _make_payload(H_X, s_X, "Z")

    def _communicate_with_coordinator(self, context, payload_X, payload_Z):
        """Send payloads to coordinator and receive corrections (two messages per round)."""
        csock = context.csockets[self.coordinator_name]
        csock.send(json.dumps(payload_X))
        csock.send(json.dumps(payload_Z))
        yield from context.connection.flush()
        msg_X = yield from csock.recv()
        msg_Z = yield from csock.recv()
        return json.loads(msg_X), json.loads(msg_Z)

    def _apply_corrections(self, corrections: list, gate: str = "X"):
        r_node, c_node = self.node_coords
        B = self.layout_manager.block_size
        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
        r_start = subgrid_data[0][0]["global_pos"][0]
        c_start = subgrid_data[0][0]["global_pos"][1]
        self.B_rows = len(subgrid_data)
        self.B_cols = len(subgrid_data[0]) if subgrid_data else B
        for r_global, c_global in corrections:
            if (
                r_start <= r_global < r_start + self.B_rows
                and c_start <= c_global < c_start + self.B_cols
            ):
                r_local = r_global - r_start
                c_local = c_global - c_start
                if self.qubit_roles[r_local][c_local] == "pQ":
                    if gate == "X":
                        self.local_qubits_target[r_local][c_local].X()
                        self.applied_X_corrections.add((r_local, c_local))
                    else:
                        self.local_qubits_target[r_local][c_local].Z()
                        self.applied_Z_corrections.add((r_local, c_local))

    # ------------------------------------------------------------------ #
    #  IQPE phase bits                                                     #
    # ------------------------------------------------------------------ #
    def _send_phase_bits(self, context, phase_bits: list):
        csock = context.csockets[self.coordinator_name]
        r_node, c_node = self.node_coords

        if c_node == 0 and r_node == 0:
            print(f"[{self.node_coords}] IQPE phase bits = {phase_bits}")
            csock.send(json.dumps(phase_bits))
        else:
            csock.send(json.dumps(-1))

        yield from context.connection.flush()

    # ------------------------------------------------------------------ #
    #  Logical-Z parity                                                    #
    # ------------------------------------------------------------------ #
    def _send_logical_parity(self, context, x_parity=None):
        """Measure the logical-Z parity by reading the row-0 data qubits
        in the Z basis. Only nodes owning global row 0 report a value;
        the rest send the -1 sentinel."""
        csock = context.csockets[self.coordinator_name]
        r_node, c_node = self.node_coords
        subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
        actual_cols = len(subgrid_data[0]) if subgrid_data else self.layout_manager.block_size

        if r_node != 0:
            csock.send(json.dumps(-1))
        else:
            parity = 0
            for c in range(actual_cols):
                if self.qubit_roles[0][c] != "pQ":
                    continue
                outcome = self.local_qubits_target[0][c].measure()
                yield from context.connection.flush()
                parity ^= int(outcome)

            print(f"[{self.node_coords}] Logical-Z physical parity = {parity}")
            csock.send(json.dumps(parity))

        yield from context.connection.flush()

    # ------------------------------------------------------------------ #
    #  Logical-X parity                                                    #
    # ------------------------------------------------------------------ #
    def _send_logical_X_parity(self, context, z_parity=None):
        """Measure the logical-X parity by reading the column-0 data
        qubits in the X basis (H followed by a Z measurement). Only nodes
        owning global column 0 report a value; the rest send the -1
        sentinel. z_parity is accepted for interface symmetry with
        _send_logical_parity and is not otherwise used."""
        csock = context.csockets[self.coordinator_name]
        r_node, c_node = self.node_coords
        B = self.layout_manager.block_size

        if c_node != 0:
            csock.send(json.dumps(-1))
        else:
            parity = 0
            subgrid_data = self.layout_manager.get_subgrid_for_node(*self.node_coords)
            actual_rows = len(subgrid_data)
            for r in range(actual_rows):
                if self.qubit_roles[r][0] != "pQ":
                    continue
                self.local_qubits_target[r][0].H()
                outcome = self.local_qubits_target[r][0].measure()
                yield from context.connection.flush()
                parity ^= int(outcome)

            print(f"[{self.node_coords}] Logical-X physical parity = {parity}")
            csock.send(json.dumps(parity))

        yield from context.connection.flush()

    # ------------------------------------------------------------------ #
    #  Noise helpers                                                       #
    # ------------------------------------------------------------------ #
    def _noisy_H(self, qubit, r, c):
        """Hadamard gate with optional depolarising noise."""
        qubit.H()
        if (
            self.error in ("hadamard", "all")
            and random.random() < self.NOISE_PROBABILITY
        ):
            choice = random.choice(["X", "Y", "Z"])
            if choice == "X":
                qubit.X()
                self.injected_X_errors.add((r, c))
                print(
                    f"[{self.node_coords}] Noise: "
                    f"{len(self.injected_X_errors) if self.injected_X_errors else 'none'}"
                )
            elif choice == "Y":
                qubit.Y()
                self.injected_X_errors.add((r, c))
                self.injected_Z_errors.add((r, c))
                print(
                    f"[{self.node_coords}] Noise X: "
                    f"{len(self.injected_X_errors)}, Z: {len(self.injected_Z_errors)}"
                )
            elif choice == "Z":
                qubit.Z()
                self.injected_Z_errors.add((r, c))
                print(
                    f"[{self.node_coords}] Noise: "
                    f"{len(self.injected_Z_errors) if self.injected_Z_errors else 'none'}"
                )

    def _noise_cnot(self, qubit1, qubit2, coords1, coords2, round_idx=None):
        """CNOT gate with optional depolarising noise on both qubits."""
        qubit1.cnot(qubit2)
        self.cnot_count += 1

        if (
            self.error in ("cnot", "all")
            and random.random() < self.NOISE_PROBABILITY
            and round_idx == 1
        ):
            qubits_and_coords = [(qubit1, coords1), (qubit2, coords2)]

            for qb, coords in qubits_and_coords:
                choice = random.choice(["X", "Y", "Z", "I"])

                def toggle_error(error_set, pos):
                    if pos in error_set:
                        error_set.remove(pos)
                    else:
                        error_set.add(pos)

                is_local_data = (
                    coords is not None
                    and 0 <= coords[0] < self.B_rows
                    and 0 <= coords[1] < self.B_cols
                    and self.qubit_roles[coords[0]][coords[1]] == "pQ"
                )

                if choice in ["X", "Y"]:
                    qb.X()
                    if is_local_data:
                        toggle_error(self.injected_X_errors, coords)

                if choice in ["Z", "Y"]:
                    qb.Z()
                    if is_local_data:
                        toggle_error(self.injected_Z_errors, coords)

            print(
                f"[{self.node_coords}] CNOT Noise applied. "
                f"X errors: {len(self.injected_X_errors)}, "
                f"Z errors: {len(self.injected_Z_errors)}"
            )