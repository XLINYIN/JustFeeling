# Weighing environment

This package contains the Isaac Lab physical environment used by the weighing agent: spoon motion, rigid powder particles, action decoding, and the USD scene assets. Endpoint data collection and perception training are outside this release.

The task wrapper in `weighing/task_environment.py` adds target-mass reward, success, overshoot, and timeout semantics.
