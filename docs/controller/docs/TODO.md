TODO
- Replace the `EIGEN_DONT_VECTORIZE` workaround in the state estimator with a proper fix (e.g., aligned Vec3 temporaries or scalarized ops) in `quadcontrol/src/estimators/StateEstimators.cc`.
- Leg controller's tau_ff and tau_cmd show discrepancies. tau_cmd generates large errors. Inspect in details
- Under RtRobot simulation.toml's realtime=true flag might not work in macosx. in that case print a warning message

- remove SimHWContext and any under context structs.
