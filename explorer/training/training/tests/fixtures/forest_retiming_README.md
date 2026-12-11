# Native forest retiming regression

`forest_retiming_map.npz` is the final **observed** voxel map from
`runs/exploration_v3/s2_forest_subvoxel_20261002`. Unknown voxels and the separate
surveyed launch prior are preserved. It is a test fixture, never loaded by the
online mapper or candidate selector.

`forest_retiming_case.json` records a 6.404 m route rejected at map revision 396,
with the measured nonzero starting velocity and yaw. The test uses the final
map (revision 601 in the original episode), not a reconstruction of revision
396. Offline replay on that final map reproduced the original four optimization
records exactly before the fix: durations 5.27, 13.57, 32.16, 58.53 seconds, then
`TIME_SCALING_FAILED`.

After fixing the geometry regularizer across time-scaling attempts, the same
case is certified at about 13.57 s. The regression checks the real mission's
30 s goal timeout, continuous clearance certification, acceleration headroom,
and preservation of the starting velocity and acceleration. This CPU result
does not establish native flight or complete exploration.
