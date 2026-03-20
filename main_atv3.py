import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score


def testar_modelo(X, y, test_size):
    X_treino, X_test, y_treino, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=42
    )

    modelo = LinearRegression()
    modelo.fit(X_treino, y_treino)

    y_pred = modelo.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    return r2, mse, rmse


def main():
    url = "https://raw.githubusercontent.com/CarlosR-SantosJr/DisciplinaInteligenciaArtificial-INTI6/main/datasets/HousingData.csv"
    df = pd.read_csv(url)

    imputer = SimpleImputer(strategy="mean")
    df_imputado = pd.DataFrame(imputer.fit_transform(df), columns=df.columns)

    correlacao = df_imputado.corr()
    cor_medv = correlacao["MEDV"].sort_values(ascending=False)

    # Selecionar Top 5
    top5 = cor_medv[1:6]

    print("\nTop 5 variáveis usadas:")
    print(top5)

    # Usar apenas as Top 5 como X
    X = df_imputado[top5.index]
    y = df_imputado["MEDV"]


    testes = {
        "25% treino": 0.75,
        "50% treino": 0.50,
        "75% treino": 0.25,
        "90% treino": 0.10
    }

    resultados = {}

    for nome, test_size in testes.items():
        r2, mse, rmse = testar_modelo(X, y, test_size)

        resultados[nome] = r2

        print(f"\n{nome}")
        print(f"R²: {r2:.4f}")
        print(f"MSE: {mse:.4f}")
        print(f"RMSE: {rmse:.4f}")

    # Melhor resultado
    melhor = max(resultados, key=resultados.get)
    print("\nMelhor desempenho:", melhor)


if __name__ == "__main__":
    main()