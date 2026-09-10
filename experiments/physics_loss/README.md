# Physics-loss experiment

The original loss checked `finish_scaled > start_scaled`. That is not a physical test because every target column has a separate mean and standard deviation. The corrected loss converts predicted temperatures back to Celsius before checking `finish > start`, then normalizes the Celsius violation by the start-temperature scale.

Run from the repository root:

```powershell
python experiments/physics_loss/run_physics_loss_experiment.py
```

The result is written to `experiments/physics_loss/outputs/physics_loss_experiment.json`. This diagnostic uses three grouped folds and 80 epochs so it remains quick to rerun; the model, features, optimizer, and penalty weight remain fixed.
