# Book Recommendation System with Deep Autoencoders & Optuna

## 📌 Project Overview

This repository contains a comprehensive Jupyter Notebook (`AutoEncoders.ipynb`) designed to construct an unsupervised, state-of-the-art Collaborative Filtering Recommendation System using Deep Autoencoders. Developed entirely within **Google Colab**, the project models complex user preferences by learning to compress and reconstruct highly sparse book interaction matrices from the **Goodreads Dataset** (`books.csv`, `to_read.csv`, and `ratings.csv`).

By integrating **Optuna**, an automated hyperparameter optimization framework, the pipeline explores various deep neural architectures, regularizations, bottleneck widths, and backpropagation optimization parameters. The main objective is to train a network capable of mapping high-dimensional, sparse user interaction profiles into dense latent configurations, and decoding them back into continuous reconstruction sequences that predict unobserved book ratings.

---

## 🛠️ Project Workflow

The implementation builds a custom collaborative training pipeline divided into four main structured blocks:

1. **Environment Setup & Dependency Ingestion**:
* Initializing external package dependencies directly within the cloud workspace environment using `!pip install optuna`.
* Importing deep learning layers (`Input`, `Dense`, `GaussianNoise`), scaling metrics (`MinMaxScaler`), and dynamic tuning suites (`optuna`) to facilitate neural computation.


2. **Data Processing & Pivot Transformation**:
* **Matrix Construction**: Merging and restructuring user rating collections into high-dimensional pivot vectors where rows correspond to unique users and columns isolate item vectors.
* **Normalization Constraints**: Scaling rating distributions uniformly to ensure mathematical stabilization during gradients backpropagation.


3. **Hyperparameter Tuning & Topology Strategy**:
* Leveraging Optuna to coordinate multi-trial searches over dynamic network archetypes, layers count, activation profiles, drop rates, and optimization parameters.
* Minimizing Reconstruction Mean Squared Error (MSE) metrics on unseen valid sets to discover highly resilient hidden configurations.


4. **Recommendation Inference**:
* Passing sparse historical customer inputs through the optimized bottleneck matrix.
* Projecting the dense matrix mapping back to empty item indexes to score, rank, and suggest hidden book assets.



---

## 🔬 Autoencoder Architectures Evaluated

The optimization routine handles three specialized variants of neural reconstruction models:

* **Basic Autoencoder**: A multi-layered dense bottleneck system which forces symmetric dimensionality compression, relying purely on structural layer constraints to capture vital user preference signals.
* **Sparse Autoencoder**: Integrates `L1 Activity Regularization` across the encoder layers. This applies a penalty constraint that forces the network to activate only the most impactful hidden units, filtering out noise in high-sparsity matrices.
* **Denoising Autoencoder**: Introduces a `GaussianNoise` injection layer directly after the structural inputs. By training the network to reconstruct clean structural preferences from corrupted inputs, it significantly boosts model generalization on unseen validation data.

---

## ⚠️ Important Considerations: Task-Related Thresholds

Certain data preprocessing boundaries, feature constraints, and structural parameters implemented within the notebook deviate from default out-of-the-box settings. These are **task-related thresholds** specifically optimized for the extreme distribution skews and extreme sparsity patterns characteristic of collaborative filtering datasets:

* **Sparsity Filtering Thresholds**: Minimum rating and user activity cutoff thresholds are chosen deliberately based on the long-tail characteristics of the Goodreads transaction matrices rather than strict textbook values.
* **Scaling Boundaries**: Normalization rules applied via the `MinMaxScaler` onto the target pivot structures are explicitly adapted to align with neural activation functions (such as handling bounded continuous output predictions).

---

## 🖥️ Local Machine & Computational Resource Limitations

> ⚠️ **Hardware Constraint Note:** > Because structural neural optimization loops, hyperparameter tuning sweeps, and complex model training runs were carried out on a **local machine/constrained cloud environment**, the resulting model performances can be **"not ideal"**.

Due to restricted local GPU/CPU hardware configurations, the capacity to perform exhaustive multi-dimensional hyperparameter grid searches, deeper hidden layering expansion, or massive cross-validation splits was bounded. In an unconstrained infrastructure environment with high-capacity distributed compute clusters, running significantly extended trial budgets would yield more optimal convergence behaviors and lowered error metrics.

---

## 💻 Technologies Used

* **Language Platform**: Python 3.x
* **Development Environment**: Google Colab / Jupyter Notebook
* **Data Ingestion & Transformation**: Pandas, NumPy, Scikit-Learn (`MinMaxScaler`)
* **Deep Learning Engine**: TensorFlow / Keras (`Model`, `Input`, `Dense`, `GaussianNoise`)
* **Hyperparameter Optimization Suite**: Optuna Framework

---

## 🚀 How to Execute the Project

1. **Dataset Placement**: Download the Goodreads recommendation files (`books.csv`, `to_read.csv`, and `ratings.csv`) and place them directly into the root execution directory of your working environment.
2. **Environment Assembly**: Install the missing suite requirements via terminal or a code cell:
```bash
pip install pandas numpy scikit-learn tensorflow optuna

```


3. **Pipeline Ingestion**: Run the cells inside `AutoEncoders.ipynb` sequentially. The execution script will ingest the source tables, format the large-scale user-item pivot arrays, spin up the automated Optuna objective function trials, and output optimized recommendations.
