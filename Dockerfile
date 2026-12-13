ARG PYTHON_IMAGE
FROM ${PYTHON_IMAGE}
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
WORKDIR /app
COPY infer.py native.py verify.py job.py ./
USER 65534:65534
CMD ["python", "-B", "job.py"]
