# gold_price_prediction.py


# Importing Libraries

import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics



def main():
    
    # Load Dataset
   
    gold_data = pd.read_csv(r"C:\Users\Rohit\Desktop\FileSpread\gold_price\gld_price_data.csv")

    print("\n--- Head ---")
    print(gold_data.head())

    print("\n--- Tail ---")
    print(gold_data.tail())

    print("\n--- Info ---")
    print(gold_data.info())

    
    # Data Preprocessing
   
    print("\n--- Missing Values ---")
    print(gold_data.isnull().sum())

    print("\n--- Statistical Summary ---")
    print(gold_data.describe())

    # Correlation Analysis
   
    correlation = gold_data.corr(numeric_only=True)

    plt.figure(figsize=(8, 8))
    sns.heatmap(
        correlation,
        cbar=True,
        square=True,
        fmt='.1f',
        annot=True,
        annot_kws={'size': 8},
        cmap='Blues'
    )
    plt.title("Correlation Heatmap")
    plt.show()

    print("\n--- Correlation with GLD ---")
    print(correlation['GLD'])

    
    # Distribution Plot
   
    sns.histplot(gold_data['GLD'], kde=True, color='green')
    plt.title("GLD Price Distribution")
    plt.show()

    
    # Time-based Sorting
    
    gold_data = gold_data.sort_values('Date')

    # Feature & Target Split
    
    X = gold_data.drop(['Date', 'GLD'], axis=1)
    Y = gold_data['GLD']

    
    # Time-based Train-Test Split
  
    split_index = int(len(gold_data) * 0.8)

    X_train = X[:split_index]
    X_test = X[split_index:]

    Y_train = Y[:split_index]
    Y_test = Y[split_index:]

    
    # Model Training
    
    regressor = RandomForestRegressor(n_estimators=100)
    regressor.fit(X_train, Y_train)

    # Prediction
    
    test_data_prediction = regressor.predict(X_test)

   
    # Evaluation
  
    error_score = metrics.r2_score(Y_test, test_data_prediction)
    print("\nR squared error :", error_score)

    
    # Visualization
    
    Y_test_list = list(Y_test)

    plt.plot(Y_test_list, color='blue', label='Actual Value')
    plt.plot(test_data_prediction, color='green', label='Predicted Value')
    plt.title('Actual Price vs Predicted Price')
    plt.xlabel('Number of values')
    plt.ylabel('GLD Price')
    plt.legend()
    plt.show()



# Run Script

if __name__ == "__main__":
    main()