FROM ghcr.io/lumina55-ai/noctnode-pytorch:2.15.0-py312-cuda13.2-ubuntu24.04-r4

RUN pip install --break-system-packages --no-cache-dir --root-user-action=ignore \
      transformers==5.27.1 accelerate==1.12.0 sentencepiece==0.2.1 \
 && test -f /usr/lib/python3.12/EXTERNALLY-MANAGED \
 && pip check

LABEL org.opencontainers.image.source="https://github.com/Lumina55-AI/noctnode-transformers"
