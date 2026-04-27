<<<<<<< HEAD
# Autism Screening Classification

This repository contains a machine learning project aimed at classifying individuals based on autism screening results. The project utilizes a dataset from Kaggle and employs various data preprocessing, exploratory data analysis (EDA), and machine learning techniques to build a predictive model.

## Table of Contents

- [Autism Screening Classification](#autism-screening-classification)
  - [Table of Contents](#table-of-contents)
  - [Dataset](#dataset)
  - [Project Structure](#project-structure)
  - [Installation](#installation)
  - [Data Preprocessing](#data-preprocessing)
  - [Exploratory Data Analysis (EDA)](#exploratory-data-analysis-eda)
  - [Modeling](#modeling)
  - [Deployment](#deployment)
  - [Results](#results)

## Dataset

The dataset used in this project is available on Kaggle: [Autism Screening Dataset](https://www.kaggle.com/datasets/faizunnabi/autism-screening). It contains various attributes related to autism screening.

## Project Structure
```
Autism_Screening_Classification
.
├── app.py              # Main Flask application for predictions
├── data/               # Stores raw and processed datasets
│   ├── Autism_Data.csv
│   └── Autism_Data_visual.csv
├── models/             # Contains trained machine learning models
│   └── best_model.pkl
├── notebooks/          # Jupyter notebooks for exploration, training, and visualization
│   ├── Data_explore.ipynb
│   ├── model.ipynb
│   └── Visual.ipynb
├── templates/          # HTML templates for the web application
│   └── index.html
├── LICENSE             # Project license
├── README.md           # This README file
├── sample_input.json
└── requirements.txt

```
## Installation

1. Clone the repository:
    ```bash
    git clone https://github.com/bhishanP/Autism-Prediction.git
    cd Autism-Prediction
    ```

2. Create a virtual environment and activate it:
    ```bash
    python -m venv venv
    venv\Scripts\activate    # On Linux: source venv/bin/activate
    ```

3. Install the required packages:
    ```bash
    pip install -r requirements.txt
    ```

## Data Preprocessing

The data preprocessing steps include:

1. Loading the dataset from the ARFF/CSV file.
2. Handling missing values in `ethnicity`, `age`, and `relation`.
3. Converting `age` to numeric and replacing outliers with the median.

The preprocessing steps are implemented in the `Data_explore.ipynb` notebook.

## Exploratory Data Analysis (EDA)

EDA includes:

1. Generating a correlation matrix to understand the relationships between features.
2. Creating pair plots to visualize the relationships between numerical features.
3. Grouping and aggregating data to analyze categorical features.

The EDA is documented in the `Visual.ipynb` notebook.

## Modeling

The modeling steps include:

1. Splitting the data into training and testing sets.
2. Training various machine learning models.
3. Evaluating the models and selecting the best one.
4. Saving the best model using `joblib`.

The modeling steps are documented in the `model.ipynb` notebook.

## Deployment

The best model is deployed using a Flask application:

1. The Flask app (`app.py`) provides an endpoint for making predictions.

To run the Flask app locally:
```bash
python app.py
```
## Results
![image](https://github.com/user-attachments/assets/8b3550a0-5c94-45c7-9c55-9af78291e8aa)
![image](https://github.com/user-attachments/assets/8d485166-0117-4388-ae0f-a08401588e83)
![image](https://github.com/user-attachments/assets/da65d20d-4ae3-4429-97ef-544eef8908b9)


=======
# Parkinson-and-Autism-disease-prediction-
>>>>>>> 0e5757f9b19579ccab6a0c71624cc1fa61bc47ad
