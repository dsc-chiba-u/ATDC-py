# syntax=docker/dockerfile:1

# Container image of the Python package atdc.
#
#   docker build -t atdc-py .
#   docker run --rm atdc-py python /opt/atdc/smoke_test.py
#
# Two stages: the wheel is built from the sources in a stage that is thrown
# away, and the final image holds only the installed package and its runtime
# dependencies (no sources, tests, documents, build tools or pip cache).
# The image is built and published by .github/workflows/build_test_push.yml.

ARG PYTHON_VERSION=3.13

# ---------------------------------------------------------------- build stage
FROM python:${PYTHON_VERSION}-slim AS build

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m pip wheel --no-deps --wheel-dir /wheels .

# -------------------------------------------------------------- runtime stage
FROM python:${PYTHON_VERSION}-slim

LABEL org.opencontainers.image.title="atdc-py" \
      org.opencontainers.image.description="Python package atdc: ATDC (A Toolkit for Density Clustering)" \
      org.opencontainers.image.source="https://github.com/dsc-chiba-u/ATDC-py" \
      org.opencontainers.image.licenses="MIT"

# MPLBACKEND: figures are written to files; there is no display in a container.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg

# atdc and its runtime dependencies (numpy, scipy, pandas, scikit-learn,
# matplotlib) from the wheel built above.
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    python -m pip install /wheels/atdc-*.whl

# Two checks that stay in the image, so that they can be repeated on the
# machine on which the container runs (the linear algebra library chooses its
# code by processor, so a check at build time says nothing about another one).
COPY tools/environment.py docker/smoke_test.py /opt/atdc/

# Unprivileged default user with a writable working directory.
RUN useradd --create-home --uid 1000 atdc \
    && install -d -o atdc -g atdc /work
USER atdc
WORKDIR /work

# Build-time checks; the build fails if one of them fails:
#   1. matrix products of the linear algebra library agree with plain sums,
#   2. the example analyses give the documented results.
RUN python /opt/atdc/environment.py --check \
    && python /opt/atdc/smoke_test.py

CMD ["python"]
