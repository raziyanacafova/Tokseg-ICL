# Reproduction image for "Evaluating Tokenization Sensitivity in Few-Shot Exemplars for In-Context Learning".
#
# CPU only. It runs the unit tests, the end-to-end smoke test, and recomputes every statistic,
# table and figure of the paper from the raw result files in runs/, then checks that the
# recomputed numbers match the published ones in results/.
# (The GPU experiments themselves were run on Google Colab; see notebooks/ and README.md.)
#
#   docker build -t tokseg-icl .
#   docker run --rm tokseg-icl                                  # everything (tests + reproduction)
#   docker run --rm -v "$PWD/output:/app/output" tokseg-icl     # same, and keep the outputs
#   docker run --rm tokseg-icl test | smoke | reproduce | bash  # single steps

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg \
    HF_HUB_OFFLINE=1

WORKDIR /app

# 1) dependencies first, so this layer is cached when only the code changes
COPY docker/requirements-docker.txt docker/requirements-docker.txt
#    (CPU-only PyTorch: much smaller than the default CUDA build; falls back to the latest CPU build
#     if this exact version is no longer offered)
RUN (pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
     || pip install torch --index-url https://download.pytorch.org/whl/cpu) \
 && pip install -r docker/requirements-docker.txt

# 2) the project
COPY . .
RUN chmod +x docker/entrypoint.sh

ENTRYPOINT ["docker/entrypoint.sh"]
CMD ["all"]
