FROM python:3.10-slim

WORKDIR /app

# Ensure predictable stdout/stderr and install curl for healthchecks.
ENV PYTHONUNBUFFERED=1 \
	APP_PORT=8501

RUN apt-get update \
	&& apt-get install -y --no-install-recommends curl \
	&& rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
# Install CPU-only PyTorch first to avoid pulling large CUDA wheels,
# then install remaining dependencies from requirements.txt without
# re-installing torch/torchvision.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
	&& sed '/^torch$/d;/^torchvision$/d' requirements.txt > requirements-no-torch.txt \
	&& pip install --no-cache-dir -r requirements-no-torch.txt

COPY . .

EXPOSE 8501

# Use APP_PORT if provided, defaulting to 8501, and bind on all interfaces.
CMD ["sh", "-c", "streamlit run app.py --server.port=${APP_PORT:-8501} --server.address=0.0.0.0"]
