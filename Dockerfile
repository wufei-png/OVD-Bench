FROM nvcr.io/nvidia/tensorrt:24.02-py3 AS install
COPY requirements.txt /tmp/requirements.txt
COPY .uv-cache/ /tmp/uv-cache/
ENV UV_SYSTEM_CERTS=1 UV_HTTP_TIMEOUT=600 UV_CACHE_DIR=/tmp/uv-cache
RUN python3 -m pip install --no-cache-dir uv==0.13.16 && if test -d /tmp/uv-cache/archive-v0; then export UV_OFFLINE=1; fi && uv pip install --target /opt/world --index-url https://pypi.org/simple -r /tmp/requirements.txt
FROM nvcr.io/nvidia/tensorrt:24.02-py3
COPY --from=install /opt/world /opt/world
ENV PYTHONPATH=/opt/world PYTHONDONTWRITEBYTECODE=1 YOLO_OFFLINE=true OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
WORKDIR /work
ENTRYPOINT []
CMD ["python3","run.py","doctor"]
