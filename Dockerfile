# libint2: conda-forge 2.13.1 (prebuilt, second-derivative integrals), installed
# by scripts/install-libint.sh into /opt/libint2. The script sets the library's
# SONAME to /opt/libint2/lib/libint2.so, so the runtime stage must keep that path.
# libxc: 7.0.0 built from source by scripts/install-libxc.sh into /opt/libxc,
# SONAME likewise its absolute path (Ubuntu 22.04's libxc-dev is 5.1.7).

# Stage 1: Build the ferric binary
FROM ubuntu:22.04 AS ferric-builder

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential cmake g++ gfortran wget ca-certificates curl \
    libeigen3-dev libopenblas-dev liblapack-dev pkg-config \
    libopenmpi-dev openmpi-bin libboost-dev patchelf zstd \
    clang libclang-dev llvm-dev \
    python3.11-dev python3.11-venv \
    && rm -rf /var/lib/apt/lists/*

COPY scripts/install-libint.sh /tmp/install-libint.sh
RUN /tmp/install-libint.sh /opt/libint2
ENV LIBINT2_PREFIX=/opt/libint2
COPY scripts/install-libxc.sh /tmp/scripts/install-libxc.sh
COPY scripts/wheels/native-pins.env /tmp/scripts/wheels/native-pins.env
RUN /tmp/scripts/install-libxc.sh /opt/libxc
ENV LIBXC_PREFIX=/opt/libxc
# The pinned 2.13.1 boys.h is stock, so ferric's boys.h override must apply;
# fail the build if it cannot (crates/ferric-integrals/shim/libint2_overrides).
# A build ARG, so it reaches the RUN steps below but not the runtime image.
ARG FERRIC_REQUIRE_PATCHED_BOYS=1

# Install Rust
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
ENV PATH="/root/.cargo/bin:${PATH}"

# Install maturin (Ubuntu 22.04's default python3 is 3.10; ferric needs 3.11)
RUN python3.11 -m venv /opt/ferric-venv \
    && /opt/ferric-venv/bin/pip install --no-cache-dir maturin numpy

# Copy source (restricted to avoid cache-busting on unrelated tree changes)
WORKDIR /ferric
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY benchmarks/harness ./benchmarks/harness

# Build workspace with MPI. JOBS caps the parallel compile jobs (default: all).
ARG JOBS
RUN cargo build --release --workspace --features mpi -j"${JOBS:-$(nproc)}"

# The CLI and its two private libraries, nothing else, for a host that wants the
# files: docker build --target ferric-payload --output type=local,dest=DIR .
# (benchmarks/crosscode/Makefile). This stops before the Python wheel.
FROM scratch AS ferric-payload
COPY --from=ferric-builder /ferric/target/release/ferric-cli /bin/ferric
COPY --from=ferric-builder /opt/libint2/lib/libint2.so /lib/libint2.so
COPY --from=ferric-builder /opt/libxc/lib/libxc.so.15 /lib/libxc.so.15

# Stage 2: Build Python bindings
FROM ferric-builder AS ferric-python-builder
RUN cd crates/ferric-python \
    && /opt/ferric-venv/bin/maturin build --release -i /opt/ferric-venv/bin/python \
    && /opt/ferric-venv/bin/pip install --no-cache-dir /ferric/target/wheels/ferric-*.whl

# Verify Python bindings
RUN /opt/ferric-venv/bin/python -c "import ferric; mol = ferric.Molecule.from_xyz_string('3\nwater\nO 0 0 0\nH 0 0 1\nH 0 1 0\n', 0, 1); print(f'natoms={mol.natoms()}')"
# Runtime stage (optional slim image)
FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    libopenblas0 liblapack3 libgomp1 python3.11 python3.11-venv \
    libopenmpi-dev openmpi-bin \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ferric-builder /opt/libint2/lib/libint2.so /opt/libint2/lib/libint2.so
COPY --from=ferric-builder /opt/libxc/lib /opt/libxc/lib
COPY --from=ferric-builder /ferric/target/release/ferric-cli /usr/local/bin/ferric
# The venv's python is a link to /usr/bin/python3.11, installed above.
COPY --from=ferric-python-builder /opt/ferric-venv /opt/ferric-venv
ENV PATH="/opt/ferric-venv/bin:${PATH}"
RUN ldconfig

WORKDIR /work
ENTRYPOINT ["ferric"]
