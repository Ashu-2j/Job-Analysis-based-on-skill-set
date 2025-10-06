# job_identification_fastai.py
# 💼 Job Role Identifier using Fast.ai + Gradio
# ----------------------------------------------
# This script trains a text classification model on job descriptions
# (from Kaggle) and launches a Gradio interface to predict job roles.

import os
import time
import zipfile
import pathlib
import pandas as pd
from fastai.text.all import *
import gradio as gr

# Handle Windows path issues
if os.name == "nt":
    pathlib.PosixPath = pathlib.WindowsPath

# --- Configuration ---
DATASET_NAME = "adityarajsrv/job-descriptions-2025-tech-and-non-tech-roles"
DATASET_DIR = "Job Descriptions Dataset"
ZIP_FILE = "job-descriptions-2025-tech-and-non-tech-roles.zip"
CSV_FILE = "job_descriptions.csv"
MODEL_FILE = "job_classifier.pkl"


# -------------------------------------------------------
# 1️⃣ Download and extract dataset
# -------------------------------------------------------
def download_dataset():
    """Download the Kaggle dataset if not already available."""
    dataset_path = Path(DATASET_DIR)

    print("\n📦 Checking dataset...")

    if (dataset_path / CSV_FILE).exists():
        print(f"✅ Dataset already available at '{dataset_path}'. Skipping download.")
        return dataset_path

    try:
        import kaggle
        print(f"⬇️  Downloading dataset from Kaggle: {DATASET_NAME}")
        kaggle.api.dataset_download_files(DATASET_NAME, path=".", unzip=False)

        print("📂 Extracting dataset...")
        with zipfile.ZipFile(ZIP_FILE, "r") as zip_ref:
            zip_ref.extractall(dataset_path)

        os.remove(ZIP_FILE)
        print("✅ Dataset downloaded and extracted successfully.")
        return dataset_path

    except Exception as e:
        print("❌ Dataset download failed.")
        print("Make sure your Kaggle API key (kaggle.json) is correctly configured.")
        print("Docs: https://www.kaggle.com/docs/api")
        print(f"Error: {e}")
        return None


# -------------------------------------------------------
# 2️⃣ Train model
# -------------------------------------------------------
def train_model(dataset_path):
    """Train a Fastai text classifier on the job descriptions dataset."""
    print("\n🧠 Loading and cleaning data...")

    df = pd.read_csv(dataset_path / CSV_FILE)
    df.dropna(subset=["Job Title", "Job Description"], inplace=True)

    # Keep job titles with enough examples to train meaningfully
    df = df.groupby("Job Title").filter(lambda x: len(x) > 10)

    print(f"✅ Data ready. Shape: {df.shape}")
    print(df.head())

    print("\n🔧 Creating DataLoaders...")
    dls = TextDataLoaders.from_df(
        df,
        text_col="Job Description",
        label_col="Job Title",
        valid_pct=0.2,
        seed=42,
        is_lm=False,
        seq_len=72
    )

    print(f"📊 Vocabulary size: {len(dls.vocab[0])}")

    print("\n🚀 Training AWD_LSTM text classifier...")
    learn = text_classifier_learner(dls, AWD_LSTM, drop_mult=0.5, metrics=accuracy)

    start = time.time()
    learn.fine_tune(4, 1e-2)
    print(f"✅ Training finished in {time.time() - start:.2f} seconds.\n")

    learn.show_results()

    print(f"💾 Saving model to '{MODEL_FILE}'...")
    learn.export(MODEL_FILE)
    print("✅ Model exported successfully.")


# -------------------------------------------------------
# 3️⃣ Build Gradio interface
# -------------------------------------------------------
def launch_gradio(learner):
    """Launch Gradio interface for job role prediction."""
    print("\n🌐 Setting up Gradio interface...")

    def predict_role(text):
        if not text.strip():
            return {}
        pred, _, probs = learner.predict(text)
        labels = learner.dls.vocab[1]
        top = sorted(
            [(labels[i], float(p)) for i, p in enumerate(probs)],
            key=lambda x: x[1],
            reverse=True
        )[:3]
        return dict(top)

    # Example job descriptions for demo
    examples = [
        ["We are looking for a Python developer experienced in Django and REST APIs."],
        ["Seeking a data analyst skilled in SQL, Pandas, and Tableau for reporting tasks."],
        ["Join our marketing team to manage social media campaigns and content creation."],
        ["Project manager needed to coordinate Agile software projects and manage cross-functional teams."]
    ]

    demo = gr.Interface(
        fn=predict_role,
        inputs=gr.Textbox(
            lines=8,
            placeholder="Paste a job description here...",
            label="Job Description"
        ),
        outputs=gr.Label(num_top_classes=3, label="Top Predicted Job Titles"),
        title="💼 Job Role Identifier",
        description=(
            "Enter a job description to predict the most likely job title.\n"
            "This model was trained using Fastai on the 'Job Descriptions 2025' Kaggle dataset."
        ),
        examples=examples,
        allow_flagging="never",
    )

    print("✅ Launching Gradio app...")
    demo.launch(share=True)


# -------------------------------------------------------
# 4️⃣ Main execution
# -------------------------------------------------------
if __name__ == "__main__":
    print("=== Job Role Identifier (Fastai + Gradio) ===")

    model_path = Path(MODEL_FILE)

    if not model_path.exists():
        print(f"⚠️  Model '{MODEL_FILE}' not found — starting training.")
        data_path = download_dataset()
        if data_path:
            train_model(data_path)
        else:
            print("❌ Could not prepare dataset. Exiting.")
            exit()
    else:
        print(f"✅ Found existing model at '{MODEL_FILE}'. Skipping training.")

    try:
        print("\n📥 Loading model for inference...")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        learn_inf = load_learner(MODEL_FILE, cpu=(device == "cpu"))
        print("✅ Model loaded successfully.")
        launch_gradio(learn_inf)
    except Exception as e:
        print(f"❌ Failed to load model or launch app. Error: {e}")
        print(f"Try deleting '{MODEL_FILE}' and rerun this script to retrain.")
