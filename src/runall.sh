#!/bin/bash
# Process every fire not already in data/feat, four workers.
cd "$(dirname "$0")/.."; mkdir -p out/logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CAP=3000 TH=${TH:-10} LRU=60
python3 src/pipe.py Marshall "CZU Lightning Cmplx" Park Oak Beckwourth > out/logs/a.log 2>&1 &
python3 src/pipe.py Eaton Palisades "LNU Lightning Cmplx" Zogg Airport > out/logs/b.log 2>&1 &
python3 src/pipe.py Camp "North Complex" "SCU Lightning Cmplx" River Fawn > out/logs/c.log 2>&1 &
python3 src/pipe.py Glass Mountain Kincade Caldor "BEU Lightning Cmplx" Borel > out/logs/d.log 2>&1 &
wait
