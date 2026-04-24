QSAR Machine Learning Model (Skeleton)
Overview

This project implements a basic QSAR (Quantitative Structure–Activity Relationship) machine learning pipeline using dummy data.

The goal is to simulate how molecular features (descriptors) can be used to predict a continuous target value such as pIC50, which represents the strength of a compound.

Objective
Build a simple and scalable machine learning pipeline
Simulate molecular descriptor data
Train a regression model
Evaluate performance using Mean Squared Error (MSE)

This project serves as a foundation for future integration with real chemical data (e.g., RDKit).

What is QSAR?

QSAR models learn the relationship between:

Input (X): Molecular features (descriptors)
Output (y): Biological activity (pIC50)

In simple terms:
Given the properties of a molecule, predict how strong it is.

Technologies Used
Python
NumPy
Scikit-learn
Pipeline Steps
Generate dummy dataset (100 samples, 50 features)
Split data into training and testing sets
Train a machine learning model (Random Forest Regressor)
Make predictions
Evaluate model using Mean Squared Error (MSE)
Project Structure

qsar_model.py → Main script containing the ML pipeline
README.md → Project documentation

How to Run

Install dependencies:
pip install numpy scikit-learn

Run the script:
python qsar_model.py

Future Improvements
Integrate real molecular data using RDKit
Try different machine learning models (Neural Networks, XGBoost, etc.)
Hyperparameter tuning
Use additional evaluation metrics
