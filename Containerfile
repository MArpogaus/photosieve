FROM ghcr.io/astral-sh/uv:0.11.32 AS uv

FROM docker.io/library/python:3.13-slim-trixie AS build
COPY --from=uv /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 \
	UV_LINK_MODE=copy \
	UV_PYTHON_DOWNLOADS=never \
	UV_PROJECT_ENVIRONMENT=/opt/photosieve/venv
WORKDIR /src
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project \
	&& UV_PROJECT_ENVIRONMENT=/opt/build-venv uv sync --frozen --no-install-project --only-group build
ARG MODEL_REVISION=4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82
ARG MODEL_SHA256=9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494
RUN python -c 'import sys, urllib.request; urllib.request.urlretrieve(*sys.argv[1:])' \
	"https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli/resolve/${MODEL_REVISION}/model.safetensors" \
	/tmp/model.safetensors \
	&& echo "${MODEL_SHA256}  /tmp/model.safetensors" | sha256sum -c - \
	&& install -D -m 0644 /tmp/model.safetensors \
		/opt/photosieve/models/siglip2-b16-v2-webli.safetensors
COPY README.md LICENSE ./
COPY src ./src
ARG VERSION=0.0.0
RUN SETUPTOOLS_SCM_PRETEND_VERSION=${VERSION#v} uv build --wheel --no-build-isolation --python /opt/build-venv/bin/python --out-dir /tmp/dist \
	&& uv pip install --python /opt/photosieve/venv/bin/python --no-deps /tmp/dist/*.whl

FROM docker.io/library/python:3.13-slim-trixie
LABEL org.opencontainers.image.source="https://github.com/MArpogaus/photosieve" \
	org.opencontainers.image.title="photosieve" \
	org.opencontainers.image.description="photosieve: photo suggestions for Nextcloud" \
	org.opencontainers.image.licenses="MIT"
ENV PATH=/opt/photosieve/venv/bin:$PATH \
	PYTHONDONTWRITEBYTECODE=1 \
	PYTHONUNBUFFERED=1
COPY --from=build /opt/photosieve /opt/photosieve
COPY params.yaml scopes.yaml entrypoint.sh /opt/photosieve/
COPY params /opt/photosieve/params
ENTRYPOINT ["/opt/photosieve/entrypoint.sh"]
