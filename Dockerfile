FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies (if any needed for faiss-cpu, etc.)
# Install system dependencies (if any needed for faiss-cpu, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy project files
COPY . /app

# Install the package with all optional extras needed for the Streamlit UI
RUN python -m pip install --upgrade pip && \
    pip install .[flwr,torch,streamlit,faiss-cpu]

# Expose Streamlit default port
EXPOSE 8501

# Default command launches Streamlit app (assumes app entry point is ecg_federated.app or similar)
# Adjust the path to your Streamlit script if different
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.enableCORS=false"]
