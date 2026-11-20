# Archived first-round results (superseded)

These runs used the first evaluation protocol: the checkpoint with the lowest
error on the **test** set was kept (two seeds; diagnostics one seed). They are
superseded by `../exp_v2.json` and `../diag_v2_*.json`, which select the
checkpoint on a separate validation set and report test error at that
checkpoint (five seeds; diagnostics three seeds). The paper uses only the v2
results. `calib*.json` are early calibration runs used to choose the task size
(n_bits) and step count. These files were written by an earlier version of
`code/sparse_parity.py` (keys `best_err`, `task_err`) and are kept for provenance.
