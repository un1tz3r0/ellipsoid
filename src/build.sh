${CXX:-g++-14} -std=c++23 -O3 -march=native -ffast-math -fno-finite-math-only -pthread -Wall -Wextra ${1:-ellipsoid.cpp} -o ${2:-ellipsoid}
