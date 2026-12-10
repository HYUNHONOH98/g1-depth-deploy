# syntax=docker/dockerfile:1
FROM ros:humble-ros-base@sha256:a18afd4a42ad603579d03b9012385dfeaf2e848423f0a6c41699766e7849c86c AS runtime
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 ros-humble-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app

FROM runtime AS python-builder
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential git python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && /usr/bin/python3 -m venv --system-site-packages /opt/venv
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install 'torch==2.7.1+cpu' --index-url https://download.pytorch.org/whl/cpu

FROM python-builder AS upstream
ARG HOLOSOMA_REV=4a0bf04cde5930af5ed59da797568d32be972525
RUN git init -q /build/holosoma \
    && git -C /build/holosoma fetch --depth 1 https://github.com/amazon-far/holosoma.git "$HOLOSOMA_REV" \
    && git -C /build/holosoma checkout --detach FETCH_HEAD \
    && test "$(git -C /build/holosoma rev-parse HEAD)" = "$HOLOSOMA_REV"

FROM runtime AS models
COPY scripts/fetch_models.py /tmp/fetch_models.py
RUN /usr/bin/python3 /tmp/fetch_models.py /opt/models

FROM upstream AS package-builder
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade 'pip==26.0.1' 'setuptools==80.9.0' 'wheel==0.45.1' 'packaging==25.0' \
    && python -m pip install --no-build-isolation 'evdev==1.9.2'

FROM package-builder AS deploy-builder
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install 'pin==3.8.0' 'cmeel-urdfdom<5' 'cmeel-tinyxml2<11' \
        '/build/holosoma/src/holosoma_inference[unitree]' \
    && python -c 'import pinocchio, unitree_interface; from holosoma_inference.policies.depth_distillation import DepthDistillationPolicy'

FROM package-builder AS sim-builder
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install 'torch==2.7.1+cpu' 'mujoco==3.6.0' mujoco-python-viewer '/build/holosoma/src/holosoma[unitree]' \
    && python -m holosoma.run_sim --help >/dev/null

FROM sim-builder AS replay-builder
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install 'numpy<2' 'viser[urdf]==1.1.1' 'imageio-ffmpeg==0.6.0' 'plotly==7.2.0'

FROM deploy-builder AS deploy-package
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install 'Pillow==12.3.0'
WORKDIR /build/deploy-package
COPY pyproject.toml .
COPY deploy ./deploy
RUN python -m pip install --no-deps --no-build-isolation .

FROM runtime AS deploy
COPY --from=deploy-package /opt/venv /opt/venv
COPY --from=upstream /build/holosoma/LICENSE /build/holosoma/NOTICE /build/holosoma/THIRD_PARTY_LICENSES /usr/share/doc/holosoma/
COPY --from=upstream /build/holosoma/src/holosoma/holosoma/data/robots/g1/main_mesh_collision_halfspherehand.urdf /opt/g1-telemetry/g1.urdf
COPY --from=models /opt/models /opt/models
COPY tests /app/tests
CMD ["python", "-m", "deploy"]

FROM runtime AS sim
RUN apt-get update && apt-get install -y --no-install-recommends \
        libegl1 libegl-mesa0 libgl1-mesa-dri libosmesa6 libxrandr2 libxcursor1 libxi6 libxinerama1 \
        libopengl0 libsm6 libxext6 libxrender1 xvfb xauth \
    && rm -rf /var/lib/apt/lists/*
COPY --from=replay-builder /opt/venv /opt/venv
COPY --from=upstream /build/holosoma/LICENSE /build/holosoma/NOTICE /build/holosoma/THIRD_PARTY_LICENSES /usr/share/doc/holosoma/
COPY sim /app/sim
COPY replay /app/replay
CMD ["bash", "/app/sim/run.sh"]
