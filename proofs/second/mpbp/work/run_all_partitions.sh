#!/bin/sh
# usage: sh work/run_all_partitions.sh PYTHON K ; one fresh complete pass over all stored partitions
for n in 35 03 22 47 48 09; do echo "=== mpbp_$n"; $1 work/run_partition.py partitions/mpbp_$n.json $2; done
