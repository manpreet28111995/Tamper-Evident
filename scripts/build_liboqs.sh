#!/usr/bin/env bash
set -euo pipefail
PREFIX="${1:-$HOME/.local}"
git clone --depth 1 --branch 0.12.0 https://github.com/open-quantum-safe/liboqs.git
cd liboqs
cmake -GNinja -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DOQS_MINIMAL_BUILD="SIG_ml_dsa_44;SIG_ml_dsa_65;SIG_ml_dsa_87" \
  -DBUILD_SHARED_LIBS=ON -DCMAKE_INSTALL_PREFIX="$PREFIX"
cmake --build build
cmake --install build
echo "export LIBOQS_PATH=$PREFIX/lib/liboqs.so"
