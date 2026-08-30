FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# Stable system dependencies. python3-venv provides ensurepip so the project's
# install step can create a virtual environment; git/curl are required by Cursor.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        python3 \
        python3-venv \
        python3-pip \
        git \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

USER ubuntu
