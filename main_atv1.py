import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score



def main():
    url = "https://raw.githubusercontent.com/CarlosR-SantosJr/DisciplinaInteligenciaArtificial-INTI6/main/datasets/HousingData.csv"
    df = pd.read_csv(url)

    # 2. Tratar valores nulos
    imputer = SimpleImputer(strategy="mean")
    df_imputado = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

    # 3. Separar X e y
    X = df_imputado.drop("MEDV", axis=1)
    y = df_imputado["MEDV"]

    # 4. Dividir treino e teste
    X_treino, X_test, y_treino, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )


    modelo = LinearRegression()
    modelo.fit(X_treino, y_treino)

    print("Modelo treinado com sucesso!")
    
    y_pred = modelo.predict(X_test)
    
    print("Predições realizadas!")
    print("Valores reais:", y_test.values[:5])
    print("Previsões:", y_pred[:5])


    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print("MSE:", mse)
    print("RMSE:", rmse)
    print("R²:", r2)

if __name__ == "__main__":
    main()