FROM ubuntu:22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV MY_INSTALL_DIR=/root/.local

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    cmake \
    git \
    wget \
    libopencv-dev \
    libpolyclipping-dev \
    curl \
    pkg-config \
    autoconf \
    libtool \
    libssl-dev \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/onnxruntime && mkdir -p ${MY_INSTALL_DIR}/onnxruntime && \
    cd /opt/onnxruntime && \
    wget -q https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-linux-x64-1.23.2.tgz && \
    tar -xzf onnxruntime-linux-x64-1.23.2.tgz --strip-components=1 && \
    mv * ${MY_INSTALL_DIR}/onnxruntime && \
    cd / && rm -rf /opt/onnxruntime
