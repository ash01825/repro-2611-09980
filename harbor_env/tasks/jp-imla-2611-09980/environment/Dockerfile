FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN pip install --no-cache-dir \
    scipy==1.15.2 \
    scikit-image==0.25.2

WORKDIR /app

COPY phantoms.py /app/phantoms.py
COPY operators.py /app/operators.py
COPY baselines.py /app/baselines.py
COPY metrics.py /app/metrics.py
COPY sampler.py /app/sampler.py
