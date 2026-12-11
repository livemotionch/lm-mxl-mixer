# syntax=docker/dockerfile:1
# lm-mxl-mixer: vision mixer for MXL, drawn on the CPU or a GPU (docs/gpu-backend.md).
#   docker build -f docker/Dockerfile -t lm-mxl-mixer:dev .
# MXL pin: dmf-mxl/mxl release/v1.1 218ddaa0a08c12ffe75fc475ae65aa3d9eef16d7, fabrics off
# (the mxl-stack functions' pin). libmxl-gpu (GPU copies of flows,
# docs/gpu-backend.md §13): livemotionch/mxl-gpu 0.3 (main ac24f3c until v0.3.0 is
# tagged: then MXL_GPU_REF=v0.3.0, and the tag in Cargo.toml), the library only.

FROM ubuntu:24.04 AS mxl
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git curl ca-certificates zip unzip tar pkg-config uuid-dev python3 \
    && rm -rf /var/lib/apt/lists/*
COPY scripts/build-mxl.sh /usr/local/bin/build-mxl.sh
RUN VCPKG_ROOT=/opt/vcpkg MXL_BUILD_DIR=/tmp/mxl /usr/local/bin/build-mxl.sh /opt/mxl \
    && rm -rf /tmp/mxl /opt/vcpkg/buildtrees /opt/vcpkg/downloads

# libmxl-gpu: no link dependencies (libmxl and libcuda are loaded at run time).
FROM mxl AS mxlgpu
# A tag or a commit.
ARG MXL_GPU_REF=v0.3.0
RUN git init -q /tmp/mxl-gpu && cd /tmp/mxl-gpu \
    && git fetch -q --depth 1 https://github.com/livemotionch/mxl-gpu "${MXL_GPU_REF}" && git checkout -q FETCH_HEAD \
    && cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DMXL_GPU_BUILD_AGENT=OFF -DMXL_GPU_BUILD_TESTS=OFF \
        -DCMAKE_INSTALL_PREFIX=/opt/mxl-gpu \
    && cmake --build build && cmake --install build \
    && rm -rf /tmp/mxl-gpu

FROM ubuntu:24.04 AS build
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential curl ca-certificates git pkg-config clang libclang-dev \
    && rm -rf /var/lib/apt/lists/*
ENV RUSTUP_HOME=/opt/rustup CARGO_HOME=/opt/cargo PATH=/opt/cargo/bin:$PATH
RUN curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain 1.98.1
WORKDIR /src
COPY Cargo.toml Cargo.lock build.rs ./
COPY src ./src
COPY web ./web
COPY examples ./examples
RUN --mount=type=cache,target=/opt/cargo/registry --mount=type=cache,target=/opt/cargo/git \
    cargo build --release --locked --features gpu --bins \
    && install -m 0755 target/release/lm-mxl-mixer target/release/mxl-pattern target/release/mxl-grab /usr/local/bin/

FROM ubuntu:24.04 AS runtime
ARG MXL_REF=218ddaa0a08c12ffe75fc475ae65aa3d9eef16d7
ARG VERSION=dev
# ffmpeg (x264) encodes the browser preview. The GPU compositor (MIXER_BACKEND)
# loads Vulkan at run time: the loader, and what NVIDIA's driver (mounted by
# the NVIDIA Container Toolkit with the capability graphics) needs, X11/Xext
# and glvnd's EGL. No Mesa: a mixer must not take a software device for a GPU.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates libstdc++6 ffmpeg libvulkan1 libx11-6 libxext6 libegl1 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /config && chown 1000:1000 /config
COPY --from=mxl /opt/mxl/lib/libmxl.so* /usr/local/lib/
COPY --from=mxlgpu /opt/mxl-gpu/lib/libmxl-gpu.so* /usr/local/lib/
COPY --from=build /usr/local/bin/lm-mxl-mixer /usr/local/bin/mxl-pattern /usr/local/bin/mxl-grab /usr/local/bin/
# CAP_SYS_NICE as a permitted file capability only (+p, not +e): a container
# granted SYS_NICE lets it into the permitted set and the mixer raises it to
# run its drawing threads SCHED_FIFO (MIXER_RT_PRIORITY); one without it
# starts as before.
RUN ldconfig && ldd /usr/local/lib/libmxl.so.1 | (! grep -q "not found") \
    && ldd /usr/local/lib/libmxl-gpu.so.0 | (! grep -q "not found") \
    && ldd /usr/local/bin/lm-mxl-mixer | (! grep -q "not found") \
    && apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libcap2-bin \
    && setcap cap_sys_nice+p /usr/local/bin/lm-mxl-mixer \
    && getcap /usr/local/bin/lm-mxl-mixer | grep -q 'cap_sys_nice=p' \
    && apt-get purge -y libcap2-bin && rm -rf /var/lib/apt/lists/*
USER 1000:1000
ENV MIXER_STATE_DIR=/config
# Web/API/metrics, NMOS.
EXPOSE 8180 3332
LABEL org.opencontainers.image.title="lm-mxl-mixer" \
      org.opencontainers.image.description="Vision mixer for MXL, CPU or GPU (Livemotion)" \
      org.opencontainers.image.version="${VERSION}" \
      io.dmf.mxl.revision="${MXL_REF}" \
      ch.livemotion.mxl-gpu.version="0.3.0"
ENTRYPOINT ["/usr/local/bin/lm-mxl-mixer"]
