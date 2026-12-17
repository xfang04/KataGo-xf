# A02 uses the synchronous_loop.sh budget. Keep the export clock in checkpoint state.
train_budget=(
  -samples-per-epoch 100000 -epochs-per-export 4
  -swa-period-samples 80000 -swa-scale 2
  -max-train-bucket-per-new-data 8 -max-train-bucket-size 500000
)
