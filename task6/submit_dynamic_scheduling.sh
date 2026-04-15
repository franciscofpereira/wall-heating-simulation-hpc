#!/bin/bash
# submit_dynamic_scheduling.sh — Submit all dynamic scheduling scaling experiments

WORKERS=(1 2 4 8 16)

echo "Submitting dynamic scheduling scaling experiments..."
echo ""

for W in "${WORKERS[@]}"; do
    echo "→ Submitting W=$W..."
    sed "s/WORKER_COUNT/$W/g" dynamic_scheduling.sh | bsub > /dev/null
    sleep 1
done

echo ""
echo "All jobs submitted. Check status:"
echo "  bstat"
