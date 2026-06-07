# DermaAI - Public Deployment Guide

This guide explains how to upload your codebase to **GitHub** and deploy it to **Hugging Face Spaces** for free, public access 24/7. This allows patients, clinicians, and researchers to access the diagnostic system via a public URL on any device without running any local servers.

---

## Step 1: Create a GitHub Repository
To share your code with the public and store it securely:
1. Go to [GitHub](https://github.com/) and log in.
2. Click **New** to create a new repository.
3. Name it (e.g., `skin-disease-diagnostic-ai`).
4. Set the visibility to **Public** or **Private**.
5. Do **not** initialize with a README, `.gitignore`, or license (we will push existing files).
6. Click **Create repository**.
7. Copy the repository URL (e.g., `https://github.com/username/skin-disease-diagnostic-ai.git`).

---

## Step 2: Push Your Local Files to GitHub
In your local command prompt or Git Bash:
1. Open terminal in the `dermaai-diagnostic-system` directory on your Desktop.
2. Initialize and push your repository:
   ```bash
   git init
   git add .
   git commit -m "Initial commit of calibrated diagnostic engine with LayerCAM XAI"
   git branch -M main
   git remote add origin <YOUR_GITHUB_REPOSITORY_URL>
   git push -u origin main -f
   ```

*Note: Since the model file `fixed_model_v2.keras` is large (~28MB), Git will push it successfully without Git LFS (Git Large File Storage limit is 100MB).*

---

## Step 3: Deploy to Hugging Face Spaces (Free 24/7 Hosting)
Hugging Face Spaces hosts Docker containers for free. We have already provided a `Dockerfile` that configures and runs your FastAPI backend and UI.

1. Go to [Hugging Face Spaces](https://huggingface.co/spaces).
2. Click **Create new Space**.
3. Fill in the following fields:
   * **Space name**: `skin-disease-diagnostic` (or any name you like).
   * **License**: Choose `apache-2.0` or leave it blank.
   * **SDK**: Select **Docker**.
   * **Template**: Select **Blank**.
   * **Space Hardware**: Choose the default **CPU Basic (Free)**.
   * **Visibility**: Select **Public**.
4. Click **Create Space**.
5. Once created, go to the **Files and versions** tab of your new Space.
6. Click **Add file** -> **Upload files**.
7. Drag and drop the following files/folders from your `dermaai-diagnostic-system` directory (and drag `embeddings.npz` separately from your Desktop to include similarity search cases):
   * `api.py`
   * `label_mapping.json`
   * `fixed_model_v2.keras`
   * `Dockerfile`
   * `static/` (upload the entire folder containing `index.html`, `app.js`, `styles.css`, etc.)
8. Click **Commit changes to main**.

Hugging Face will automatically detect the `Dockerfile`, build the container, install all dependencies (FastAPI, OpenCV, TensorFlow), load your custom 19-class calibrated model, and start the web server!

Once the status changes to **Running**, anyone can access your diagnostic interface at:
`https://huggingface.co/spaces/<your-username>/<your-space-name>`

---

## Features Built in this Release:
1. **Calibrated Confidence Score**: Shows both Raw Model Confidence and Temperature-Scaled Calibrated Confidence side-by-side.
2. **LayerCAM Heatmap Localization**: Provides pixel-perfect lesion boundary visualization.
3. **Scan Archive & Differential Diagnosis**: Dynamically displays the top-5 alternative diagnoses.
4. **Offline setup**: Includes a local `run.bat` fallback if you want to run locally.
