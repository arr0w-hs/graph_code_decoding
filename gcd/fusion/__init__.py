"""Adaptive logical fusion of two graph codes in the setting of Bell, Pettersson
and Paesani (PRX Quantum 4, 020328, 2023).

  graphs          BPP's optimised graph codes
  optimal         exact optimum within BPP's fuse-first protocol (Target, solve)
  heuristics      policies from single-code value functions (V_dc, lpx) and the ordered bound
  interleaved     exact optimum when Pauli measurements may precede the fusion
  pairing         exact optimum when any pair (t_A, s_B) may be fused
  multi_logical   two logicals encoded jointly in one code
  ltdecode        access to BPP's LTdecode (external/LTdecode)

Solvers with a command line run as `python -m gcd.fusion.optimal OUT.json 5 6 ...`.
"""
