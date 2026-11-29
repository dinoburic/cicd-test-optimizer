"""2-opt local search adapted for asymmetric cost matrices.

Note: a 2-opt move reverses a route segment, which changes the direction of
every edge inside it. Move costs must therefore be evaluated on the full
segment, not with the symmetric-TSP four-edge delta formula.
"""
