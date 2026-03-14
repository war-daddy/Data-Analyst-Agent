import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, accuracy_score
import io

class DataAgent:
    def __init__(self, df: pd.DataFrame):
        self.raw_df = df
        self.df = df.copy()
        
    def get_overview(self):
        """Returns shape, missing values, and dtypes."""
        shape = self.df.shape
        missing_vals = self.df.isnull().sum()
        missing_vals = missing_vals[missing_vals > 0]
        dtypes = self.df.dtypes
        return {"shape": shape, "missing_vals": missing_vals, "dtypes": dtypes}
        
    def clean_data(self):
        """Basic data cleaning: lowercase columns, drop duplicates, simple imputation."""
        # Normalize columns
        self.df.columns = self.df.columns.str.lower().str.replace(' ', '_')
        
        # Identify types
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        cat_cols = self.df.select_dtypes(exclude=[np.number]).columns
        
        # Handle Missing values
        # Numeric: Fill with median
        if len(num_cols) > 0:
            self.df[num_cols] = self.df[num_cols].fillna(self.df[num_cols].median())
        
        # Categorical: Fill with mode
        for col in cat_cols:
            if self.df[col].isnull().sum() > 0:
                self.df[col] = self.df[col].fillna(self.df[col].mode()[0])
                
        # Drop duplicates
        initial_len = len(self.df)
        self.df = self.df.drop_duplicates()
        dups_removed = initial_len - len(self.df)
        
        return {
            "num_cols": list(num_cols),
            "cat_cols": list(cat_cols),
            "dups_removed": dups_removed
        }
        
    def get_summary_stats(self):
        return self.df.describe()
        
    def get_correlations(self):
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        if len(num_cols) > 1:
            return self.df[num_cols].corr()
        return None

    def plot_correlation_heatmap(self):
        corr = self.get_correlations()
        if corr is not None:
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
            plt.title("Correlation Heatmap")
            return fig
        return None
        
    def plot_distributions(self, max_cols=5):
        num_cols = self.df.select_dtypes(include=[np.number]).columns
        figs = []
        for i, col in enumerate(num_cols):
            if i >= max_cols: break
            fig, ax = plt.subplots(figsize=(6, 4))
            sns.histplot(self.df[col], kde=True, ax=ax)
            plt.title(f"Distribution of {col}")
            figs.append(fig)
        return figs
        
    def plot_categorical(self, max_cols=3):
        cat_cols = self.df.select_dtypes(exclude=[np.number]).columns
        figs = []
        for i, col in enumerate(cat_cols):
            if i >= max_cols: break
            # Only plot if it's not a high cardinality column (like ID/Names)
            if self.df[col].nunique() < 20: 
                fig, ax = plt.subplots(figsize=(6, 4))
                sns.countplot(y=self.df[col], order=self.df[col].value_counts().index, ax=ax)
                plt.title(f"Frequency of {col}")
                figs.append(fig)
        return figs

    def find_target_suggestion(self):
        """Attempts to guess a target variable for prediction."""
        # Typically looking for things like 'sales', 'target', 'price', 'churn', 'status'
        lower_cols = [c.lower() for c in self.df.columns]
        keywords = ['price', 'sales', 'target', 'label', 'amount', 'status', 'churn', 'revenue']
        for kw in keywords:
            for col in self.df.columns:
                if kw in col.lower():
                    return col
        return self.df.columns[-1] # Fallback to last column
        
    def train_simple_model(self, target_col):
        """Trains a basic regression or classification model."""
        if target_col not in self.df.columns:
            return {"error": f"Target column '{target_col}' not found"}
            
        # Drop rows where target is NaN (should be handled by clean_data, but just in case)
        df_model = self.df.dropna(subset=[target_col]).copy()
        
        # Only use numeric features for the simple MVP
        features = df_model.select_dtypes(include=[np.number]).columns.drop(target_col, errors='ignore')
        
        if len(features) == 0:
            return {"error": "No numeric features available to train a model."}
            
        X = df_model[features]
        y = df_model[target_col]
        
        # Check if classification or regression
        is_classification = False
        if pd.api.types.is_numeric_dtype(y):
            if y.nunique() <= 10: # Interpret as classification
                is_classification = True
        else:
            is_classification = True
            
        # For non-numeric target in classification, encode it
        if is_classification and not pd.api.types.is_numeric_dtype(y):
            y = y.astype('category').cat.codes
            
        # Handle completely singular target cases
        if y.nunique() <= 1:
            return {"error": "Target column has only one unique value. Cannot train model."}
            
        # Split
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        if is_classification:
            from sklearn.linear_model import LogisticRegression
            from sklearn.metrics import accuracy_score
            model = LogisticRegression(max_iter=1000)
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = accuracy_score(y_test, preds)
            metric_name = "Accuracy"
        else:
            from sklearn.linear_model import LinearRegression
            from sklearn.metrics import r2_score
            model = LinearRegression()
            model.fit(X_train, y_train)
            preds = model.predict(X_test)
            score = r2_score(y_test, preds)
            metric_name = "R-squared"
            
        return {
            "type": "Classification" if is_classification else "Regression",
            "model_name": "Logistic Regression" if is_classification else "Linear Regression",
            "features_used": list(features),
            "target": target_col,
            "metric_name": metric_name,
            "score": score
        }
