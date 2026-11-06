FROM python:3.11-slim

# Build tools and the fetcher for NuSMV.
RUN apt-get update \
    && apt-get install -y --no-install-recommends wget ca-certificates build-essential \
    && rm -rf /var/lib/apt/lists/*

# NuSMV 2.6.0. With it on the path, Layer 3 uses the model-checked back-end and the
# cross-validation test in tests/test_layers.py runs instead of skipping. The committed
# results were produced on the native back-end; results/raw/episodes.csv records which
# back-end each episode used, so the two are distinguishable rather than conflated.
RUN wget -q https://nusmv.fbk.eu/distrib/NuSMV-2.6.0-linux64.tar.gz \
    && tar -xzf NuSMV-2.6.0-linux64.tar.gz \
    && cp NuSMV-2.6.0-Linux/bin/NuSMV /usr/local/bin/ \
    && chmod +x /usr/local/bin/NuSMV \
    && rm -rf NuSMV-2.6.0* \
    && NuSMV -help > /dev/null

WORKDIR /workspace

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

ENV PYTHONPATH=/workspace

# The default command runs the test suite, so that a build failure and a broken package
# are distinguishable without an extra step.
CMD ["pytest", "-q"]
