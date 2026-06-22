#!/bin/bash
# Isaac Gym chunked filter for large DFC datasets
# Usage: bash scripts/run_filter_chunks.sh

# No set -e: Isaac Gym segfaults on memory leak, must continue
cd ~/DRO_xin/DRO-Grasp
source ~/anaconda3/etc/profile.d/conda.sh
conda activate isaacgym

INPUT="tmp/dfc_filter/all_grasps_id_v3.pt"
OUTDIR="tmp/dfc_filter/v3_chunks"
CHUNK_SIZE=100
BATCH_SIZE=4

mkdir -p "$OUTDIR"

# Get total count
TOTAL=$(python3 -c "import torch; print(len(torch.load('$INPUT', map_location='cpu')))")
echo "Total grasps: $TOTAL"
echo "Chunk size: $CHUNK_SIZE"
echo "Chunks: $(( (TOTAL + CHUNK_SIZE - 1) / CHUNK_SIZE ))"
echo ""

for ((start=0; start<TOTAL; start+=CHUNK_SIZE)); do
    end=$((start + CHUNK_SIZE))
    if [ $end -gt $TOTAL ]; then end=$TOTAL; fi
    
    CHUNK_NAME="chunk_${start}_${end}"
    OUTPUT="$OUTDIR/${CHUNK_NAME}.pt"
    
    if [ -f "$OUTPUT" ]; then
        passed=$(python3 -c "import torch; d=torch.load('$OUTPUT',map_location='cpu'); print(len(d['metadata']) if 'metadata' in d else 0)")
        echo "[$start-$end] SKIP (already done, $passed passed)"
        continue
    fi
    
    echo "=== [$start-$end] $(date) ==="
    python scripts/filter_dfc_grasps.py \
        --input "$INPUT" \
        --output "$OUTPUT" \
        --start_idx $start \
        --end_idx $end \
        --batch_size $BATCH_SIZE \
        --gpu 0
    RC=$?

    # Segfault (139) or other crash: skip this chunk, continue
    if [ $RC -ne 0 ]; then
        echo "  -> CRASHED (exit $RC), skipping chunk [$start-$end]"
        echo ""
        continue
    fi

    passed=$(python3 -c "import torch; d=torch.load('$OUTPUT',map_location='cpu'); print(len(d['metadata']) if 'metadata' in d else 0)")
    echo "  -> $passed passed"
    echo ""
done

echo "=== Merging all chunks ==="
python3 -c "
import torch, glob, os
outdir = '$OUTDIR'
chunks = sorted(glob.glob(os.path.join(outdir, 'chunk_*.pt')))
all_meta = []
for c in chunks:
    d = torch.load(c, map_location='cpu')
    if 'metadata' in d:
        all_meta.extend(d['metadata'])
    print(f'  {os.path.basename(c)}: {len(d.get(\"metadata\",[]))} entries')

output = '$OUTDIR/../filtered_v3_all.pt'
torch.save({'metadata': all_meta}, output)
print(f'Total filtered: {len(all_meta)}')
print(f'Saved to {output}')
"

echo "Done at $(date)"
