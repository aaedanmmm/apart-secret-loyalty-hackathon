FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/cache/huggingface \
    TRANSFORMERS_CACHE=/cache/huggingface

WORKDIR /workspace
COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs
COPY scale_dependence ./scale_dependence
RUN python -m pip install --no-cache-dir .

ENTRYPOINT ["python", "-m"]
CMD ["loyalty_sa.extract", "--help"]
