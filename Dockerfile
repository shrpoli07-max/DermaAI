# Use a lightweight python image
FROM python:3.10-slim

# Install system dependencies for OpenCV and other packages
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Install dependencies directly
RUN pip install --no-cache-dir fastapi uvicorn python-multipart Pillow opencv-python tensorflow

# Copy application files (referencing skin_model_v2.keras directly)
COPY api.py /app/api.py
COPY label_mapping.json /app/label_mapping.json
COPY skin_model_v2.keras /app/skin_model_v2.keras
COPY embeddings.npz /app/embeddings.npz

# Create the static folder inside the container and move frontend files into it
RUN mkdir -p /app/static
COPY index.html /app/static/index.html
COPY app.js /app/static/app.js
COPY style.css /app/static/style.css
COPY reliability_diagram.png /app/static/reliability_diagram.png

# Expose port 7860 (Hugging Face default)
EXPOSE 7860

# Run the application on port 7860
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "7860"]
