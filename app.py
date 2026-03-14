import streamlit as st
import pandas as pd
from data_agent import DataAgent

st.set_page_config(page_title="Autonomous Data Analyst AI", layout="wide")

def main():
    st.title("🤖 Autonomous Data Analyst AI")
    st.markdown("Upload your dataset and get automated cleaning, insights, and predictions.")

    # 1. File Upload Phase
    uploaded_file = st.file_uploader("Upload CSV or Excel file", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith('.csv'):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
                
            st.success("Dataset successfully loaded!")
            
            # Initialize DataAgent
            agent = DataAgent(df)
            
            # Sidebar Navigation
            st.sidebar.header("Analysis Sections")
            sections = ["1. Dataset Overview", "2. Data Cleaning Summary", 
                        "3. Exploratory Analysis", "4. Visualizations", 
                        "5. Key Insights", "6. Predictions", "7. Recommendations"]
            choice = st.sidebar.radio("Go to", sections)
            
            # --- Perform cleaning immediately behind the scenes so stats reflect clean data ---
            with st.spinner("Agent is preprocessing and cleaning data..."):
                cleaning_stats = agent.clean_data()
            
            if choice == "1. Dataset Overview":
                st.header("1. Dataset Overview")
                stats = agent.get_overview()
                
                col1, col2 = st.columns(2)
                col1.metric("Rows", stats["shape"][0])
                col2.metric("Columns", stats["shape"][1])
                
                st.subheader("Raw Data Preview")
                st.dataframe(agent.raw_df.head(10))
                
                if not stats["missing_vals"].empty:
                    st.warning("Missing Values Detected in Raw Data:")
                    st.write(stats["missing_vals"])
                else:
                    st.info("No missing values detected in the raw dataset.")
                    
            elif choice == "2. Data Cleaning Summary":
                st.header("2. Data Cleaning Summary")
                st.write(f"The Autonomous Agent performed the following actions:")
                st.write(f"- **Standardized Column Names** (lowercased, removed spaces)")
                st.write(f"- **Dropped Duplicate Rows:** {cleaning_stats['dups_removed']}")
                st.write(f"- **Imputed Missing Numeric Values** with median for {len(cleaning_stats['num_cols'])} numeric columns.")
                st.write(f"- **Imputed Missing Categorical Values** with mode for {len(cleaning_stats['cat_cols'])} non-numeric columns.")
                
                st.subheader("Cleaned Data Preview")
                st.dataframe(agent.df.head(10))
                
            elif choice == "3. Exploratory Analysis":
                st.header("3. Exploratory Analysis (Cleaned Data)")
                st.subheader("Summary Statistics")
                st.dataframe(agent.get_summary_stats())
                
                st.subheader("Correlation Matrix")
                corr = agent.get_correlations()
                if corr is not None:
                    st.dataframe(corr.style.background_gradient(cmap='coolwarm'))
                else:
                    st.info("Not enough numeric columns to generate a correlation matrix.")
                    
            elif choice == "4. Visualizations":
                st.header("4. Visualizations")
                st.markdown("Automatically generated charts based on data types.")
                
                st.subheader("Correlation Heatmap")
                fig_corr = agent.plot_correlation_heatmap()
                if fig_corr:
                    st.pyplot(fig_corr)
                    
                st.subheader("Numerical Distributions")
                dist_figs = agent.plot_distributions()
                for fig in dist_figs:
                    st.pyplot(fig)
                    
                st.subheader("Categorical Frequencies")
                cat_figs = agent.plot_categorical()
                for fig in cat_figs:
                    st.pyplot(fig)
                    
            elif choice == "5. Key Insights":
                st.header("5. Key Insights")
                st.write("Based on statistical algorithms, the agent highlights the following patterns:")
                
                # Rule-based insights generation
                corr = agent.get_correlations()
                if corr is not None:
                    # Find highly correlated features
                    upper_tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
                    high_corr = [column for column in upper_tri.columns if any(upper_tri[column] > 0.7)]
                    
                    if high_corr:
                        st.info(f"**Strong Positive Correlation:** `{', '.join(high_corr)}` show strong positive correlations with other variables.")
                    
                    neg_corr = [column for column in upper_tri.columns if any(upper_tri[column] < -0.7)]
                    if neg_corr:
                        st.info(f"**Strong Negative Correlation:** `{', '.join(neg_corr)}` show strong negative correlations with other variables.")
                        
                st.write(f"**Data Completeness:** The dataset had `{cleaning_stats['dups_removed']}` duplicate rows which were successfully removed to prevent skewed modeling.")
                
            elif choice == "6. Predictions":
                st.header("6. Predictive Modeling")
                st.write("The agent attempts to train a simple machine learning model to predict a target variable.")
                
                # Let user pick target column, suggest one automatically
                target_suggestion = agent.find_target_suggestion()
                
                target_col = st.selectbox(
                    "Select a Target Column for Prediction", 
                    options=agent.df.columns,
                    index=list(agent.df.columns).index(target_suggestion) if target_suggestion in agent.df.columns else 0
                )
                
                if st.button(f"Train Model targeting '{target_col}'"):
                    with st.spinner("Training predictive model..."):
                        result = agent.train_simple_model(target_col)
                        
                        if 'error' in result:
                            st.error(result['error'])
                        else:
                            st.success(f"Model Trained Successfully!")
                            st.metric(label=f"Model Performance ({result['metric_name']})", value=f"{result['score']:.4f}")
                            
                            st.write("### Model Details")
                            st.write(f"- **Task Type:** {result['type']}")
                            st.write(f"- **Algorithm:** {result['model_name']}")
                            st.write(f"- **Features Used:** {len(result['features_used'])} columns")
                            with st.expander("View Feature List"):
                                st.write(result['features_used'])
                                
            elif choice == "7. Recommendations":
                st.header("7. Actionable Recommendations")
                st.markdown("""
                Based on automated analysis, here are synthesized recommendations:
                
                1. **Feature Engineering:** Evaluate the highly correlated features mentioned in the 'Key Insights' tab. You might want to remove one of the correlated pairs to reduce multicollinearity before advanced modeling.
                2. **Data Collection:** If the predictive accuracy in Section 6 is low, consider fetching more historical data or enriching the dataset with external complementary features.
                3. **Monitoring Anomalies:** Although the AI cleaned median/mode values, verify physically in your upstream database pipelines why those structural null values existed initially.
                """)
                
        except Exception as e:
            st.error(f"Error processing the file: {e}")
            
if __name__ == "__main__":
    main()
