import re

with open("/home/gabri/tesi/dis_surface_mesure_prova.py", "r") as f:
    content = f.read()

replacement = """
                        x_flip = 0
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = r + dr, c + dc
                            if (0 <= nr < self.B_rows and 0 <= nc < self.B_cols 
                                and self.qubit_roles[nr][nc] == "pQ" 
                                and x_parity[nr][nc] == 1):
                                x_flip ^= 1
                        round_syndrome[(r, c)] = raw ^ x_flip
                        if raw ^ x_flip == 1:
                            print(f"[{self.node_coords}] zQ({r}, {c}) error: raw={raw}, x_flip={x_flip}")
"""

content = content.replace("""
                        x_flip = 0
                        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                            nr, nc = r + dr, c + dc
                            if (0 <= nr < self.B_rows and 0 <= nc < self.B_cols 
                                and self.qubit_roles[nr][nc] == "pQ" 
                                and x_parity[nr][nc] == 1):
                                x_flip ^= 1
                        round_syndrome[(r, c)] = raw ^ x_flip""", replacement)

with open("/home/gabri/tesi/dis_surface_mesure_prova.py", "w") as f:
    f.write(content)
