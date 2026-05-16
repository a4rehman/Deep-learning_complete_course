# Deep Learning Mastery

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Premium_AI_Platform-FF4B4B.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep_Learning-orange.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Production_AI-yellow.svg)
![Level](https://img.shields.io/badge/Level-Beginner_to_Research-success.svg)

Deep Learning Mastery is a complete beginner-to-research-level AI engineering course and Streamlit platform. It is designed like a premium AI specialization, modern bootcamp, research lab, and FAANG interview preparation system in one repository.

## Features

- 24 structured learning phases
- 156 complete topic modules
- Theory, math, visual intuition, code, exercises, quizzes, interviews, projects, notes, and notebooks for every topic
- Premium Streamlit dashboard with dark and light themes
- Searchable course navigation
- GPU status panel
- AI playground with dataset upload and training simulation
- Dataset explorer and visualization tools
- Quiz interface
- Interview preparation section
- Research paper explorer
- AI mentor page
- Progress tracking, achievements, bookmarks, and note exports
- Production AI roadmap covering deployment, monitoring, RAG, fine-tuning, and MLOps

## Learning Roadmap

1. Deep Learning Fundamentals
2. Math for Deep Learning
3. Python for Deep Learning
4. Neural Networks
5. Backpropagation
6. Optimization
7. CNNs
8. RNN, LSTM, and GRU
9. Transformers
10. LLMs
11. Generative AI
12. GANs
13. Autoencoders
14. Computer Vision
15. NLP
16. RAG Systems
17. Fine-Tuning
18. Multimodal AI
19. Reinforcement Learning
20. MLOps for Deep Learning
21. Model Deployment
22. Research Papers
23. Real-World Projects
24. Interview Preparation

## Topic Structure

Every topic contains:

- `theory.md`
- `practice.py`
- `notebook.ipynb`
- `exercises.md`
- `quiz.json`
- `interview_questions.md`
- `mini_project.md`
- `notes.md`

## Installation

```bash
cd Deep_Learning_Mastery
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux:

```bash
cd Deep_Learning_Mastery
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## GPU Setup

For NVIDIA GPUs:

1. Install the latest NVIDIA driver.
2. Install CUDA and cuDNN versions compatible with your PyTorch or TensorFlow build.
3. Verify the GPU:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

For TensorFlow:

```python
import tensorflow as tf
print(tf.config.list_physical_devices("GPU"))
```

If no GPU is available, the platform still runs on CPU. Heavy model training should be moved to Google Colab, Kaggle, Paperspace, RunPod, or a cloud GPU instance.

## Dashboard Screens

- Home Dashboard: roadmap, metrics, GPU status, daily AI challenge
- Course Modules: theory, practice, exercises, quiz, interview prep, project, notes, notebook
- AI Playground: upload CSVs, inspect data, compare model ideas, visualize training curves
- Research Mode: paper-reading and reproduction workflow
- Interview Prep: deep learning, PyTorch, TensorFlow, CNN, transformer, LLM, and system design questions
- AI Mentor: guided explanations and study strategy
- Progress: achievements, bookmarks, and phase completion view

## Deployment Guide

Local:

```bash
streamlit run app.py
```

Streamlit Community Cloud:

1. Push this folder to GitHub.
2. Create a Streamlit app.
3. Set the entry point to `Deep_Learning_Mastery/app.py`.
4. Add secrets if you connect hosted LLM APIs.

Docker outline:

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0"]
```

## Production AI Notes

Production deep learning is more than training accuracy. Track:

- Data quality and drift
- Model accuracy, latency, memory, and cost
- GPU utilization
- Prompt and retrieval quality for LLM systems
- Bias, privacy, and safety risks
- Rollback and model versioning
- Monitoring and alerting

## Contribution Guide

Contributions should improve clarity, correctness, or practical depth.

1. Keep explanations simple before adding math.
2. Include runnable examples.
3. Add shape notes for tensor-heavy lessons.
4. Include production trade-offs.
5. Keep notebooks lightweight and reproducible.

## Project Goal

This repository is built to become:

- A complete deep learning bootcamp
- A portfolio-quality GitHub project
- A FAANG AI interview preparation platform
- A real-world AI development ecosystem
- A research-level learning system
- A production AI engineering roadmap
