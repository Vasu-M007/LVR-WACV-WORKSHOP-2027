"""gridsim: the GridSim task and the silent forced-choice evaluation harness used in this project.

Modules
-------
grid           the 3x3 colour grid, input conditions (image / text formats), rendering, codebooks, D4 operations
swaps          tile-swap histories (endpoint-matched families) and prompt construction for the swap task
items          paired item generation for the D4 task (same grids, histories and codebooks in every condition)
harness        `Scorer`: loads a VLM and scores items by next-token log-probabilities over the valid answers
interventions  answer-position attention masking (used by the H8 and P3a' causal tests)
stats          the grid-clustered bootstrap (`Boot`) used by every analysis
"""
