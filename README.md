# Author Detection System

A Natural Language Processing project that identifies the author of a given text passage using three different models: **Vector Space Model (VSM)**, **N-gram Language Model**, and a **Neural Network (MLP)**.

## Overview

This project downloads books from [Project Gutenberg](https://www.gutenberg.org/) for four classic authors, splits them into 500-word passages, and trains models to classify which author wrote a given passage.

### Authors
- **Mark Twain**
- **Jane Austen**
- **Arthur Conan Doyle**
- **H.G. Wells**

## Models & Results

| Model | Validation Accuracy | Test Accuracy |
|-------|-------------------|---------------|
| VSM (TF-IDF + Cosine Similarity) | 96.25% | 93.75% |
| N-gram Language Model (Trigram) | 98.75% | 96.88% |
| Neural Network (MLP) | 98.75% | 96.88% |

## Project Structure

```
nlp-author-detection/
├── author_detection.ipynb   # Main notebook with all models
├── nlp_project/
│   ├── data/                # Preprocessed dataset (pkl files)
│   ├── models/              # Trained model files
│   └── vocab/               # Vocabulary files
├── .gitignore
└── README.md
```

## How It Works

1. **Data Collection**: Downloads 5 books per author from Project Gutenberg
2. **Preprocessing**: Cleans text, tokenizes, and splits into 500-word passages (200 per author)
3. **Train/Val/Test Split**: 70% / 10% / 20% stratified split
4. **Model Training**:
   - **VSM**: Builds TF-IDF vectors and class centroids, classifies by cosine similarity
   - **N-gram**: Builds unigram/bigram/trigram language models per author with Add-K smoothing
   - **MLP**: Trains a neural network on TF-IDF features using PyTorch

## Requirements

- Python 3.x
- NumPy
- PyTorch
- Requests

## Usage

Open `author_detection.ipynb` in Google Colab or Jupyter Notebook and run all cells sequentially.

## License

This project was developed as a final project for **CENG 3526 - Natural Language Processing**.
