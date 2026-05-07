import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import mlflow
import mlflow.sklearn

if __name__ == "__main__":
    url = "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv"
    print("Mengunduh data...")
    df = pd.read_csv(url)
    
    df = df.fillna(df.median())
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    print("Melatih model Random Forest...")
    model = RandomForestClassifier(n_estimators=50, random_state=42)
    model.fit(X, y)
    
    mlflow.sklearn.log_model(model, "model")
    print("✅ Model berhasil dilatih dan dibungkus oleh MLflow!")