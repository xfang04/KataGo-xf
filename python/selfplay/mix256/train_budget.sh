# A02 uses the synchronous_loop.sh budget. Keep the export clock in checkpoint state.
train_budget=(
  -samples-per-epoch 100000 -epochs-per-export 2
  -lr-cycle-up-epochs 1 -lr-cycle-down-epochs 1
  -swa-period-samples 80000 -swa-scale 8
  -max-train-bucket-per-new-data 8 -max-train-bucket-size 500000
)
