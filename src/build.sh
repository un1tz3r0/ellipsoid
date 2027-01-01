#!/bin/sh
# Usage: sh build.sh [source] [output] [extra flags...]
# Uses the newest installed g++, which must be version 14 or newer. Set CXX to choose another compiler.

if [ -z "${CXX:-}" ]; then
    for candidate in g++-16 g++-15 g++-14 g++; do
        version=$("$candidate" -dumpversion 2>/dev/null) || continue
        if [ "${version%%.*}" -ge 14 ]; then
            CXX=$candidate
            break
        fi
    done
fi
if [ -z "${CXX:-}" ]; then
    echo "build.sh: no suitable compiler found; install GCC 14 or newer, or set CXX" >&2
    exit 1
fi

source=${1:-ellipsoid.cpp}
output=${2:-ellipsoid}
[ $# -gt 0 ] && shift
[ $# -gt 0 ] && shift

echo "Building $output with $CXX"
# CXX is unquoted so that it can hold a wrapper too, such as "ccache g++-15"
exec $CXX -std=c++23 -O3 -march=native -ffast-math -fno-finite-math-only -pthread -Wall -Wextra "$source" -o "$output" "$@"
