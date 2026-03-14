# Autonomous Data Analyst AI

This is a Streamlit-based web application that acts as an Autonomous Data Analyst. You can upload a dataset (CSV/Excel) and it will automatically:
1. Identify the dataset shape, missing values, and dtypes.
2. Clean the data (standardize columns, drop duplicates, impute missing values).
3. Perform Exploratory Data Analysis (Summary Stats, Correlations).
4. Generate visualizations (Distributions, Heatmaps, Categorical Frequencies).
5. Extract key statistical insights.
6. Attempt to train a predictive Machine Learning model on a target variable of your choice.
7. Provide high-level recommendations based on the findings.

## Prerequisites
- Python 3.8+

## Installation

1. Create a virtual environment and activate it:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Running the App

Start the Streamlit development server by running:
```bash
streamlit run app.py
```

This will open a new tab in your default web browser where you can upload your CSV/Excel files and browse the analysis sections.

## Technologies Used
- **Frontend:** Streamlit
- **Data Processing:** Pandas, NumPy
- **Visual Analytics:** Matplotlib, Seaborn
- **Predictive Modeling:** Scikit-Learn
