# The image of instaGRAAL (CONVENTIONS.md § 15): the wheel (dist/*.whl) with
# its gpu extra, on NVIDIA's CUDA toolkit. release.yml builds it from the
# released wheel, docker.yml from master's. Run it with --gpus all.

# Each variant's base comes from release.yml and docker.yml (build-args: BASE).
ARG BASE=nvidia/cuda:11.8.0-devel-ubuntu22.04
FROM ${BASE}

# Python 3.12, from deadsnakes on Ubuntu 22.04, with its headers: pycuda
# publishes only an sdist, which pip builds with them, gcc, g++ and the base's
# CUDA toolkit. hdf5-tools (h5ls, h5dump) reads the contact maps.
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update \
    && apt-get upgrade -y \
    && apt-get install -y --no-install-recommends \
        gcc g++ software-properties-common hdf5-tools curl ca-certificates \
    && . /etc/os-release \
    && if [ "$VERSION_ID" = "22.04" ]; then \
        add-apt-repository -y ppa:deadsnakes/ppa && apt-get update; \
    fi \
    && apt-get install -y --no-install-recommends python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/*
RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

COPY dist/*.whl /tmp/dist/
RUN wheel=$(ls /tmp/dist/*.whl) \
    && pip install --no-cache-dir "${wheel}[gpu]" \
    && rm -rf /tmp/dist

WORKDIR /work
