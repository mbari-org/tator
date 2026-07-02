# Tator RQ transcode worker with NVIDIA FFmpeg (NVENC) support.
#   DOCKER_BUILDKIT=1 docker build -t mbari/tator_transcode_worker_gpu:$GIT_VERSION \
#     -f containers/tator_transcode_worker_gpu/Dockerfile .
ARG CUDA_IMAGE=nvidia/cuda:13.2.0-cudnn-runtime-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG APT_REPO_HOST=http://archive.ubuntu.com/ubuntu/
ENV APT_REPO_HOST=${APT_REPO_HOST}
RUN sed -i "s;http://archive.ubuntu.com/ubuntu/;${APT_REPO_HOST};" /etc/apt/sources.list.d/ubuntu.sources 2>/dev/null || true
RUN if [ -f /etc/apt/sources.list ]; then sed -i "s;http://archive.ubuntu.com/ubuntu/;${APT_REPO_HOST};" /etc/apt/sources.list; fi

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        ffmpeg \
        python3 \
        python3-venv \
        python3-pip \
        python3-setuptools \
        fastjar \
        libsm6 \
        libxext6 \
        libxrender1 \
        libpng16-16 \
        libfreetype6 \
        python3-opencv \
        && rm -rf /var/lib/apt/lists/*

# Fail the build if this FFmpeg has no NVENC encoders (wrong base or package set).
RUN ffmpeg -hide_banner -encoders 2>/dev/null | grep -E 'h264_nvenc|hevc_nvenc' >/dev/null \
    || (echo "ERROR: ffmpeg in this image has no h264_nvenc/hevc_nvenc; use a newer CUDA/Ubuntu base or a custom FFmpeg build." && false)

ENV PATH="/tator/bin:${PATH}"

RUN python3 -m venv /tator
COPY containers/tator_client/requirements.txt /tmp/requirements.txt
RUN . /tator/bin/activate && pip --no-cache-dir install --upgrade pip \
    && pip --no-cache-dir install -r /tmp/requirements.txt \
    && python -m pip install setuptools \
    && rm /tmp/requirements.txt

COPY scripts/transcoder /scripts
COPY scripts/packages/tator-py/dist/*.whl /tmp/
RUN pip3 install /tmp/*.whl && rm -f /tmp/*.whl
 
WORKDIR /bento4
RUN wget http://zebulon.bok.net/Bento4/binaries/Bento4-SDK-1-6-0-632.x86_64-unknown-linux.zip
COPY containers/tator_transcode_worker_gpu/files/md5sum_checks.txt /tmp/checks.txt
RUN md5sum --check /tmp/checks.txt
RUN unzip Bento4-SDK-1-6-0-632.x86_64-unknown-linux.zip
# Install Bento4
RUN cp /bento4/Bento4-SDK-1-6-0-632.x86_64-unknown-linux/bin/* /usr/local/bin/
RUN rm -r /bento4

WORKDIR /scripts

ENV TATOR_H264_ENCODER=h264_nvenc
ENV TATOR_HEVC_ENCODER=hevc_nvenc 
