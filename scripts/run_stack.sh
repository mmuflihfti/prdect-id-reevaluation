#!/bin/bash
# all encoder fits for the stacking ensemble (two at a time, about 5 GB each); finished fits are skipped
export OMP_NUM_THREADS=2 MALLOC_ARENA_MAX=2
( for k in 0 1 2 3 4; do echo indobert emotion inner $k; echo indolem emotion inner $k; echo indolem emotion outer $k; echo indobert sentiment inner $k; done
  for t in emotion sentiment; do for k in 0 1 2 3 4; do echo xlmr $t inner $k; done; done ) | xargs -P 2 -L 1 python -u 18_stack_encoders.py 2>/dev/null
echo STACK FITS DONE
