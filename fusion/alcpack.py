"""Stand-in for the unpublished `alcpack` dependency of LTdecode/graphs.py."""
import itertools


def local_complementation(g, v):
    g = g.copy()
    nb = list(g.neighbors(v))
    for a, b in itertools.combinations(nb, 2):
        if g.has_edge(a, b):
            g.remove_edge(a, b)
        else:
            g.add_edge(a, b)
    return g
