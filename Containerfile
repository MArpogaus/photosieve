FROM ghcr.io/astral-sh/uv:0.11.32@sha256:df4cae8f3a96d175e2e5f992e597550000edbe78fdc2594d5cd8de1a217f504c AS uv

FROM docker.io/library/python:3.13-slim-trixie@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534 AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
	UV_LINK_MODE=copy \
	UV_PYTHON_DOWNLOADS=never \
	UV_PROJECT_ENVIRONMENT=/opt/photosieve/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-build --no-install-project \
	&& UV_PROJECT_ENVIRONMENT=/opt/build-venv uv sync --frozen --no-build --no-install-project --only-group build
ARG MODEL_REVISION=4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82
ARG MODEL_SHA256=9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494
RUN python -c 'import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])' \
	"https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli/resolve/${MODEL_REVISION}/model.safetensors" \
	/tmp/model.safetensors \
	&& echo "${MODEL_SHA256}  /tmp/model.safetensors" | sha256sum -c - \
	&& install -D -m 0644 /tmp/model.safetensors \
		/opt/photosieve/models/siglip2-b16-v2-webli.safetensors
ARG FACE_SHA256=64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff
RUN python -c 'import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])' \
	https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
	/tmp/face_landmarker.task \
	&& echo "${FACE_SHA256}  /tmp/face_landmarker.task" | sha256sum -c - \
	&& install -m 0644 /tmp/face_landmarker.task /opt/photosieve/models/
ARG YUNET_REVISION=eb9f4f2d4b79b58e5513b5d25d5f0243a8357bf4
ARG YUNET_SHA256=8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4
RUN python -c 'import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])' \
	"https://media.githubusercontent.com/media/opencv/opencv_zoo/${YUNET_REVISION}/models/face_detection_yunet/face_detection_yunet_2023mar.onnx" \
	/tmp/yunet.onnx \
	&& echo "${YUNET_SHA256}  /tmp/yunet.onnx" | sha256sum -c - \
	&& install -m 0644 /tmp/yunet.onnx /opt/photosieve/models/
COPY README.md LICENSE ./
COPY src ./src
ARG VERSION=0.0.0
RUN SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION#v} uv build --wheel --no-build-isolation --python /opt/build-venv/bin/python --out-dir /tmp/dist \
	&& uv pip install --python /opt/photosieve/venv/bin/python --no-deps /tmp/dist/*.whl

FROM docker.io/library/python:3.13-slim-trixie@sha256:608ead88b4be5e5f73e861b3fc7cc07076c9565a907051140a252e4d7be36534
LABEL org.opencontainers.image.source="https://github.com/MArpogaus/photosieve" \
	org.opencontainers.image.title="photosieve" \
	org.opencontainers.image.description="photosieve: group and grade photos" \
	org.opencontainers.image.licenses="MIT"
ENV PATH=/opt/photosieve/venv/bin:$PATH \
	PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1
RUN apt-get update \
	&& apt-get install -y --no-install-recommends libegl1 libgles2 \
	&& rm -rf /var/lib/apt/lists/*
COPY --from=build /opt/photosieve /opt/photosieve
RUN photosieve --help >/dev/null \
	&& python -c 'from photosieve.features import embedding, faces; from photosieve.config import read_config; c = read_config(None)["features"]; embedding.load(**c["embedding"]); faces.load(**c["faces"])'
WORKDIR /data
ENTRYPOINT ["photosieve"]
