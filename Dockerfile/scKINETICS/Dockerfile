# syntax=docker/dockerfile:1
FROM anaconda/miniconda:26.9.4@sha256:60deefe8646e7e91d75618e33749153f925538fba1e6160fe033882c973a331b

ARG SCKINETICS_REF=851f1ba112157fe2b7e57e6637fbe57c9db57653

USER root

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates git build-essential && \
    rm -rf /var/lib/apt/lists/*

RUN umask 022 && \
    git clone https://github.com/sd68515/scKINETICS_py311_r441.git /opt/scKINETICS && \
    git -C /opt/scKINETICS checkout --detach "${SCKINETICS_REF}" && \
    CONDA_CHANNELS=conda-forge,bioconda CONDA_CHANNEL_PRIORITY=strict \
    /opt/miniconda3/bin/conda env create --prefix /opt/miniconda3/envs/sckinetics \
    --file /opt/scKINETICS/environment-sckinetics.yml && \
    /opt/miniconda3/bin/conda clean --all --yes

ARG USER_UID=1000
ARG USER_GID=1000
RUN test "${USER_UID}" -gt 0 && test "${USER_GID}" -gt 0 && \
    (getent group "${USER_GID}" >/dev/null || groupadd --gid "${USER_GID}" sckinetics) && \
    useradd --create-home --uid "${USER_UID}" --gid "${USER_GID}" sckinetics && \
    install -d -o sckinetics -g "${USER_GID}" /work

ENV HOME=/home/sckinetics
ENV PYTHONPATH=/opt/scKINETICS
WORKDIR /work
USER sckinetics

RUN /opt/miniconda3/bin/conda run --no-capture-output --prefix /opt/miniconda3/envs/sckinetics python - <<'PY'
import os
import sys
from pathlib import Path

from sckinetics import EM, VelocityGraph, tf_targets
from rpy2.robjects.packages import importr

assert os.geteuid() != 0
assert Path(sys.prefix) == Path("/opt/miniconda3/envs/sckinetics")
assert Path(tf_targets.__file__).resolve().is_relative_to("/opt/scKINETICS")

for package in (
    "ChIPseeker", "GenomicFeatures", "GenomicRanges", "BiocGenerics",
    "IRanges", "S4Vectors", "TxDb.Mmusculus.UCSC.mm10.knownGene",
    "TxDb.Mmusculus.UCSC.mm39.knownGene", "TxDb.Hsapiens.UCSC.hg38.knownGene",
):
    importr(package)
print("scKINETICS import and R annotation dependencies OK")
PY

ENTRYPOINT ["/opt/miniconda3/bin/conda", "run", "--no-capture-output", "--prefix", "/opt/miniconda3/envs/sckinetics", "python"]
CMD ["--help"]
