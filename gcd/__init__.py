"""gcd: loss-tolerant measurements and fusions on graph codes.

  gcd.sampling     searching short logical operators (ISD, Canteaut-Chabaud,
                   pools, QDistRnd bridge, distance lower bounds)
  gcd.unheralded   measurement policies under unheralded loss: operator tables,
                   exact optimum, union bounds, policies, rollout study, values/
  gcd.fusion       adaptive logical fusion (BPP setting): exact solvers,
                   heuristic policies, pairing and multi-logical codes

The shared modules of the repository (tableau, stabiliser_code, generalised_spf,
...) stay at the top level and are imported by their plain names.
"""
