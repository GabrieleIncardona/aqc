"""
Follow-up diagnostic. The previous test (test_rotz_only.py) showed that
rot_Z under STAB gives WRONG / deterministic-but-flipped results even for
theta=pi/2 (which should be a perfect 50/50 split for a |+> state).

This script checks three things to localize the bug:

  (A) Does the bug appear with SMALL, exact (n, d) pairs (e.g. d=2,
      n=1 for theta=pi/2), removing any large-integer / floating-point
      rounding issue from d=20?

  (B) Does using the NATIVE gates (Z(), S()) instead of rot_Z give the
      CORRECT textbook result? If yes, the bug is specifically in how
      rot_Z is handled (not in H/measure/STAB itself).

  (C) Does switching to QFormalism.KET (full state vector, no STAB
      restriction) fix rot_Z? If yes, this CONFIRMS the bug is STAB's
      handling of rot_Z specifically, and KET (or DM) is the workaround.

Run with: python test_rotz_followup.py
"""
import netsquid as ns
import numpy as np
from squidasm.sim.stack.program import Program, ProgramContext, ProgramMeta
from squidasm.run.stack.run import run as run_simulation
from squidasm.util.util import create_complete_graph_network
from netsquid_netbuilder.modules.qlinks.perfect import PerfectQLinkConfig
from netsquid_netbuilder.modules.clinks.default import DefaultCLinkConfig
from netsquid_netbuilder.modules.qdevices.generic import GenericQDeviceConfig
from netqasm.sdk.qubit import Qubit


class RotZSmallProgram(Program):
    def __init__(self, mode, theta_n=None, theta_d=None):
        self.mode = mode  # "rotz_small_half_pi", "rotz_small_pi", "native_S", "native_Z"
        self.theta_n = theta_n
        self.theta_d = theta_d

    @property
    def meta(self) -> ProgramMeta:
        return ProgramMeta(name="t", csockets=[], epr_sockets=[], max_qubits=2)

    def run(self, context: ProgramContext):
        conn = context.connection
        q = Qubit(conn)
        q.H()  # |+>

        if self.mode == "rotz_small_half_pi":
            q.rot_Z(n=self.theta_n, d=self.theta_d)  # caller supplies small exact n,d for pi/2
        elif self.mode == "rotz_small_pi":
            q.rot_Z(n=self.theta_n, d=self.theta_d)  # small exact n,d for pi
        elif self.mode == "native_S":
            q.S()  # native S gate = diag(1, i) = rot_Z(pi/2) standard
        elif self.mode == "native_Z":
            q.Z()  # native Z gate = diag(1, -1) = rot_Z(pi) standard

        q.H()
        outcome = q.measure()
        yield from conn.flush()
        return int(outcome)


def run_test(label, formalism, mode, theta_n=None, theta_d=None, num_runs=30):
    ns.set_qstate_formalism(formalism)
    cfg = create_complete_graph_network(
        node_names=["alice"], link_typ="perfect",
        link_cfg=PerfectQLinkConfig(state_delay=100),
        clink_typ="default", clink_cfg=DefaultCLinkConfig(delay=500),
        qdevice_typ="generic", qdevice_cfg=GenericQDeviceConfig(num_qubits=10),
    )
    programs = {"alice": RotZSmallProgram(mode, theta_n, theta_d)}
    results = run_simulation(config=cfg, programs=programs, num_times=num_runs)
    outcomes = [res for node_results in results for res in node_results]
    print(f"{label}: outcomes={outcomes} P(1)={sum(outcomes)/num_runs:.2f}")


if __name__ == "__main__":
    print("=== (A) Small exact (n,d) under STAB ===")
    run_test("STAB rot_Z theta=pi/2 (n=1,d=1)", ns.QFormalism.STAB,
              "rotz_small_half_pi", theta_n=1, theta_d=1)
    run_test("STAB rot_Z theta=pi   (n=1,d=0)", ns.QFormalism.STAB,
              "rotz_small_pi", theta_n=1, theta_d=0)

    print("\n=== (B) Native gates under STAB (should be textbook-correct) ===")
    run_test("STAB native S (=pi/2)", ns.QFormalism.STAB, "native_S")
    run_test("STAB native Z (=pi)  ", ns.QFormalism.STAB, "native_Z")

    print("\n=== (C) Same rot_Z calls under KET formalism (full state vector) ===")
    run_test("KET  rot_Z theta=pi/2 (n=1,d=1)", ns.QFormalism.KET,
              "rotz_small_half_pi", theta_n=1, theta_d=1)
    run_test("KET  rot_Z theta=pi   (n=1,d=0)", ns.QFormalism.KET,
              "rotz_small_pi", theta_n=1, theta_d=0)
    run_test("KET  rot_Z theta=pi/2 (n=524288,d=20, LARGE)", ns.QFormalism.KET,
              "rotz_small_half_pi", theta_n=524288, theta_d=20)
    run_test("KET  rot_Z theta=pi   (n=1048576,d=20, LARGE)", ns.QFormalism.KET,
              "rotz_small_pi", theta_n=1048576, theta_d=20)