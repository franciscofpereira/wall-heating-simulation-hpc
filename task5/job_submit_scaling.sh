#!/bin/bash
# submit_scaling.sh — Submit all parallel scaling experiments

WORKERS=(1 2 4 8 16 32 64)

echo "Submitting parallel scaling experiments..."
echo ""

for W in "${WORKERS[@]}"; do
    echo "→ Submitting W=$W..."
    sed "s/WORKER_COUNT/$W/g" job_template.sh | bsub > /dev/null
    sleep 1
done

echo ""
echo "All jobs submitted. Check status:"
echo "  bstat"
