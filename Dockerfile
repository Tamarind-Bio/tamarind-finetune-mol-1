# Mol-1 finetuning on Tamarind. Public base only; the weights and reference data are baked because the run has no network.
#
# Upstream: molence/Mol-1 (Apache-2.0) at commit e6e64866ee89640a91cef7ee777a85f1d8be03bb (main on 2026-11-10), the
# `mol/` tree the built-in image's base build uses. The weights (mol-1-base.pt, 2.2 GB) and reference data (common/,
# 0.7 GB) are the files upstream's README links on its own release host; nobody has stated a licence for the weights.
FROM nvidia/cuda:12.8.1-base-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONUNBUFFERED=1

# gcc + libc6-dev: Triton compiles a small launcher with the system C compiler on first use (the cuequivariance triangle
# kernels); without it every input past a few dozen tokens fails. python3-dev builds crcmod (build-time checksums).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip python3-venv python3-dev ca-certificates curl gcc libc6-dev \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# torch 2.10 is the newest release the `cuda12` extra accepts (the `cuda` extra needs CUDA 13 drivers). The cu128 build
# carries every GPU the platform offers. The assert needs no GPU.
RUN pip install --index-url https://download.pytorch.org/whl/cu128 --extra-index-url https://pypi.org/simple torch==2.10.0 \
    && python -c "import torch; f = torch._C._cuda_getArchFlags(); print(torch.__version__, f); \
assert torch.__version__.endswith('+cu128'), torch.__version__"

# Mol-1 from the pinned commit (the source tree is removed after the install; /opt/venv holds the package).
ARG MOL1_SHA=e6e64866ee89640a91cef7ee777a85f1d8be03bb
RUN mkdir -p /opt/mol-1-src \
    && curl -fsSL "https://github.com/molence/Mol-1/archive/${MOL1_SHA}.tar.gz" | tar xz -C /opt/mol-1-src --strip-components=1 \
    && pip install "/opt/mol-1-src[cuda12]" \
    && cd / && rm -rf /opt/mol-1-src

# The Tamarind SDK from the pinned commit of the public repo (PyPI 0.7.1 lacks tm.log_dataset), and the build checker.
RUN pip install crcmod==1.7 \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz
COPY build_tools/verify_download.py /opt/build/verify_download.py

# Weights and reference data under MOL_ROOT_DIR (outside /app, which the uploaded source replaces). Size and CRC-64 are
# from the objects' HEAD responses on 2026-12-01.
ARG MOL1_RELEASE=https://mol-1-release.oss-cn-shanghai.aliyuncs.com
RUN mkdir -p /opt/mol_data/checkpoint \
    && curl -fL --retry 5 --retry-delay 10 "${MOL1_RELEASE}/checkpoint/mol-1-base.pt" -o /opt/mol_data/checkpoint/mol-1-base.pt \
    && python /opt/build/verify_download.py /opt/mol_data/checkpoint/mol-1-base.pt 2393615173 13509967511109555021 \
    && chmod -R a+rX /opt/mol_data
RUN curl -fL --retry 5 --retry-delay 10 "${MOL1_RELEASE}/common.tar.gz" -o /tmp/common.tar.gz \
    && python /opt/build/verify_download.py /tmp/common.tar.gz 228632768 11747065286447538204 \
    && tar -xzf /tmp/common.tar.gz -C /opt/mol_data && rm -f /tmp/common.tar.gz \
    && chmod -R a+rX /opt/mol_data

# The fused LayerNorm extension JIT-compiles with nvcc per GPU architecture on first use; the PyTorch LayerNorm needs
# no compile and works on every tier.
ENV MOL_ROOT_DIR=/opt/mol_data \
    LAYERNORM_TYPE=torch

COPY build_tools/verify_readable.py /opt/build/verify_readable.py
RUN mol doctor && test -s /opt/mol_data/checkpoint/mol-1-base.pt \
    && test -s /opt/mol_data/common/components.cif \
    && test -s /opt/mol_data/common/clusters-by-entity-40.txt \
    && python /opt/build/verify_readable.py /opt/mol_data/checkpoint/mol-1-base.pt \
        /opt/mol_data/common/components.cif /opt/mol_data/common/clusters-by-entity-40.txt

WORKDIR /app
COPY . /app
