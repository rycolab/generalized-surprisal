#!/bin/sh
set -eu
eig="${EIGEN_INCLUDE:-$(Rscript -e 'cat(system.file("include", package="RcppEigen"))')}"
if [ "$(uname -s)" = Darwin ]; then
  set -- -framework Accelerate
else
  set -- -lopenblas
fi
"${CXX:-c++}" -O3 -std=c++17 -w -DEIGEN_DONT_PARALLELIZE -fPIC -shared -I"$eig" moment.cpp -o moment.so "$@"
