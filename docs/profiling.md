# Profiling and simulation validation

Run a calibration campaign in a fresh directory after installing TensorFleet
with the [README setup instructions](../README.md#quick-start-macos-apple-silicon).

```sh
tensorfleet benchmark-simulation --output runs/profile-campaign --steps 100 --repeats 3
```

The campaign uses two CPU/Gloo workers. It profiles one successful calibration
run and compares its predictions with independent baseline, frequent checkpoint,
and controlled straggler runs. Read `profile.json` for the measured cost inputs
and `validation.json` for measured and predicted times and per-run errors. The
default 25% error threshold applies to both timing scopes in every case. The CLI
returns exit code 2 if a case exceeds it.

Use the calibration run to try a checkpoint cadence offline:

```sh
tensorfleet search-candidates --profile runs/profile-campaign/calibration \
  --checkpoint-intervals 1 2 4 8 --fail-step 5
```

Keep the model, device, worker count and data settings fixed for comparisons.
Collect new calibration data if those settings change. The injected delays
exercise a controlled straggler scenario. Real shared resource contention and
restart warm-up still need separate calibration.

See the [metrics reference](metrics.md) and
[accuracy validation contract](architecture.md#accuracy-validation).
