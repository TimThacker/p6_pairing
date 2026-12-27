"""p6bound -- exact minimum bounding sets for N-1-1 branch contingencies.

Companion code for T. N. Thacker, "Minimum Bounding Sets for N-1-1 Branch Contingencies
Under Thermal and Voltage Limits in Linear Network Models".

Modules (pure NumPy/SciPy unless noted):

* :mod:`p6bound.linear.dc`         -- DC model, PTDF/LODF, cycle-space projector, pair algebra
* :mod:`p6bound.linear.bounds`     -- Proposition 1, Theorems 1, 2, 5 constants and checks
* :mod:`p6bound.linear.lowrank`    -- low-rank outage models, Haynsworth inertia, Woodbury pair formula
* :mod:`p6bound.linear.search`     -- best-first search (Algorithm 1), DC thermal study, work bound
* :mod:`p6bound.linear.hitting`    -- exact minimum hitting set of tie sets
* :mod:`p6bound.linear.adjustment` -- Helly / Caratheodory witness helpers
* :mod:`p6bound.common.toy`        -- small networks (four-bus Fig. 1 example, grids, rings)
* :mod:`p6bound.common.data`       -- stored study results and paper table builders
* :mod:`p6bound.common.plotting`   -- notebook style
* :mod:`p6bound.nonlinear.ac`         -- AC Newton and Newton-Kantorovich guarantees (pandapower)
* :mod:`p6bound.linear.energy`     -- the energy model, its search and brute force (pandapower)
* :mod:`p6bound.linear.linearized` -- power-mismatch linearization, for comparison (pandapower)
* :mod:`p6bound.common.cases`      -- test-system names and AC loader (pandapower)
"""
__version__ = "0.1.0"
