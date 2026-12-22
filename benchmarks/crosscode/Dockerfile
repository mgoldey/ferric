# syntax=docker/dockerfile:1
# Runtime image for the benchmarks/crosscode timing harness.
#
# Everything except ferric itself comes from official release channels:
# NWChem from Ubuntu, Psi4 from conda-forge, PySCF from PyPI. ferric is staged
# by `make extract-ferric` and copied in last, so a new ferric build re-runs
# only the final layers.
#
# Nothing lives under /root: the Makefile runs the container as the calling
# user, so that results written to the bind mount are not owned by root.

FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl bzip2 \
        python3 python3-venv \
        libopenblas0-pthread libgfortran5 libstdc++6 libgcc-s1 \
        openmpi-bin libopenmpi3t64 \
        nwchem procps \
    && rm -rf /var/lib/apt/lists/*

# Psi4 from conda-forge into its own prefix (the build the Psi4 project
# publishes; it links MKL). Only the `psi4` launcher goes on PATH, so the conda
# prefix's python, curl and OpenMP runtime do not shadow the system's. The
# package cache is a BuildKit cache mount: a rebuild of this layer downloads
# nothing it already has, and no installer or tarball is left in the image.
ARG PSI4_VERSION=1.11
ARG PSI4_PYTHON=3.12
ENV MAMBA_ROOT_PREFIX=/opt/micromamba
RUN --mount=type=cache,target=/opt/micromamba/pkgs,sharing=locked \
    curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest \
        | tar -xj -C /usr/local bin/micromamba \
 && micromamba create -y -p /opt/psi4 -c conda-forge --strict-channel-priority \
        "psi4=${PSI4_VERSION}" "python=${PSI4_PYTHON}" \
 && ln -s /opt/psi4/bin/psi4 /usr/local/bin/psi4 \
 && psi4 --version

# PySCF and the harness's own dependencies, from the lock file, on the system
# Python (no interpreter download).
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_PYTHON_PREFERENCE=only-system \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project
ENV PATH="/opt/venv/bin:${PATH}"

# ferric payload (binary + its two private shared libraries). The binary
# records libint2 and libxc by absolute path (/opt/libint2/lib/libint2.so,
# /opt/libxc/lib/libxc.so.15), so those paths are recreated; no
# LD_LIBRARY_PATH, which would also reach Psi4 and PySCF.
COPY ferric/ /opt/ferric/
RUN mkdir -p /opt/libint2/lib /opt/libxc/lib \
 && ln -s /opt/ferric/lib/libint2.so /opt/libint2/lib/libint2.so \
 && ln -s /opt/ferric/lib/libxc.so.15 /opt/libxc/lib/libxc.so.15 \
 && ln -s /opt/ferric/bin/ferric /usr/local/bin/ferric \
 && ferric --version
ENV FERRIC_BIN=/usr/local/bin/ferric

# A writable home for whichever user the container runs as.
ENV HOME=/tmp
WORKDIR /work
CMD ["/bin/bash"]
