# SAM 3 (Meta, SAM License) behind a small HTTP server. The weights are not in the image:
# they are downloaded at the first start into the volume mounted on /models (see README).
FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir torch==2.10.0 torchvision==0.25.0 \
    --index-url https://download.pytorch.org/whl/cu128
ARG SAM3_COMMIT=a922b94a49a24e442a452361d1cc661bd969d2f4
# setuptools: sam3 imports pkg_resources, removed from setuptools 82. einops, psutil, pycocotools
# and scipy are imported by sam3 but missing from its dependencies.
RUN pip install --no-cache-dir "setuptools<81" einops==0.8.1 pycocotools==2.0.10 pillow==12.0.0 \
    psutil==7.1.3 scipy==1.16.3 \
    "git+https://github.com/facebookresearch/sam3.git@${SAM3_COMMIT}" \
    && python -c "import sam3.model_builder, sam3.model.sam3_image_processor"

RUN useradd -m app && mkdir /models && chown app /models
USER app
ENV HF_HOME=/models
COPY server.py /server.py
CMD ["python", "/server.py"]
