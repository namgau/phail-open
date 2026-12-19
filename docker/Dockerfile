# Two-model policy server for the PhAIL simulation stage, built from the organisers' public base image.
#   docker build -f docker/Dockerfile -t phail-dual .      (BuildKit; about 45 GB pulled, 48 GB unpacked)
# The image of our final entry is used only as the store of the two fine-tuned checkpoints, the converted MolmoBot
# weights and the frozen MolmoBot environment. README.md, "Where each part comes from", says how to make them yourself.

FROM positro/pi05-droid@sha256:9564a3f6bf0f4a14e7596e0d8d6c91f691321e1c9786f1773d5c818a9d79196d AS official
RUN rm -rf /opt/positronic/checkpoints/pi05_droid_jointpos

FROM namgau/vit_quay_lai_xe_tang@sha256:cf90c733eba36f40b9a3b6f1193a13fc2e23f6afcda937b1add73aeba275038a AS artifacts

# From scratch, because a layer that deletes the base checkpoint does not make the image smaller and the grader
# refuses images over about 55 GB unpacked.
FROM scratch
COPY --from=official / /
# The MolmoBot environment has absolute links to the place it was made in, so it keeps that path.
COPY --from=artifacts /home/iec/sontung_veryIMPORTANT/phail/uv-python /home/iec/sontung_veryIMPORTANT/phail/uv-python
COPY --from=artifacts /home/iec/sontung_veryIMPORTANT/phail/MolmoBot /home/iec/sontung_veryIMPORTANT/phail/MolmoBot
COPY --from=artifacts /home/iec/sontung_veryIMPORTANT/phail/home/.cache/huggingface /home/iec/sontung_veryIMPORTANT/phail/home/.cache/huggingface
COPY --from=artifacts /home/iec/sontung_veryIMPORTANT/phail/models/MolmoBot-Img-DROID-bf16 /opt/phail/MolmoBot-Img-DROID
COPY --from=artifacts /home/iec/sontung_veryIMPORTANT/phail/models/mbft_s1500/expert_bf16.pt /opt/phail/molmobot_expert.pt
COPY --from=artifacts /opt/positronic/checkpoints/pi05_v4 /opt/phail/pi05
COPY serving /opt/phail/serving

# The base image's settings that the server needs: FROM scratch does not inherit them.
ENV PATH=/.venv/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/root/.local/bin \
    LD_LIBRARY_PATH=/usr/local/cuda/lib64 \
    PYTHONPATH=/positronic:/positronic/client:/positronic/wire:/positronic/model_server:/positronic/vocabulary:/positronic/evals:/openpi \
    VIRTUAL_ENV=/.venv UV_PROJECT_ENVIRONMENT=/.venv UV_OFFLINE=1 UV_NO_SYNC=1 UV_LINK_MODE=copy \
    OPENPI_DATA_HOME=/opt/positronic/openpi-data PYTHONUNBUFFERED=1 \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt \
    NVIDIA_VISIBLE_DEVICES=all NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    HF_HOME=/home/iec/sontung_veryIMPORTANT/phail/home/.cache/huggingface \
    MOLMOBOT_EXPERT=/opt/phail/molmobot_expert.pt
WORKDIR /positronic
ENTRYPOINT ["/positronic/.venv/bin/python", "/opt/phail/serving/dual_policy.py", "--model.molmobot_root=/home/iec/sontung_veryIMPORTANT/phail/MolmoBot/MolmoBot"]
