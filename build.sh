#!/bin/bash
set -eu
for mod in ground loss; do
 g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -ffast-math -shared -fPIC "$mod.cpp" -o "$mod.so"
done
for L in 6 8 10; do
 g++ -std=c++17 -O3 -march=native -fPIC -shared -DDIM=$L opt.cpp -o opt$L.so
done
