from data import load_data
from preprocessing import *
from models import get_models
from metrics import evaluate_ranking
from graphics import *
import pandas as pd
import numpy as np
from sklearn.base import clone


def main():
    df = load_data()

    X,y = prepare_data(df) 

    X_train, X_test, y_train, y_test = split_data(X,y)
    porcentajes = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]

    #print("Train:", X_train.shape)
    #print("Test:", X_test.shape)

    models=get_models()
    resultats={}
    prediccions = {}
    resultats_percentatges = {}

    # Convertimos los datos a arrays para poder seleccionar muestras
    X_train_np = X_train.to_numpy()
    y_train_np = y_train.to_numpy()


    #Entrenem i avaluem cada model
    for name, model in models.items():
        resultats_percentatges[name] = {}

        for percentatge in porcentajes:

            # Número de muestras que utilizaremos
            n = max(1, int(len(X_train) * percentatge / 100))

            # Seleccionamos aleatoriamente las muestras
            np.random.seed(42)
            indices = np.random.choice(len(X_train), n, replace=False)

            X_subset = X_train_np[indices]
            y_subset = y_train_np[indices]

            # Entrenamos el modelo
            model_actual = clone(model)
            model_actual.fit(X_subset, y_subset)

            # Predecimos sobre el mismo conjunto de test
            y_pred = model_actual.predict(X_test)

            # Calculamos las métricas
            scores = evaluate_ranking(y_test.to_numpy(), y_pred)

            resultats_percentatges[name][percentatge] = scores
            """
            model.fit(X_train, y_train)
            y_pred=model.predict(X_test)

            scores=evaluate_ranking(y_test.to_numpy(),y_pred)
            resultats[name]=scores

            # Guardem les prediccions
            prediccions[name] = y_pred"""
            print(name, percentatge, scores)

    print("\nRANKING EVALUATION RESULTS")
    print("-" * 50)

    for model_name, scores in resultats.items():

        print(f"\n{model_name}")

        for metric, value in scores.items():
            print(f"{metric}: {value:.4f}")
    """
    print("\n--- COMPARACIÓ: REAL VS PREDICTE ---")
    
    # 1. Creem un DataFrame amb el rànquing real
    df_comp = pd.DataFrame({"Real": y_test.values})
    
    # 2. Afegim les prediccions netejades de cada model
    for name, y_pred in prediccions.items():
        arr = np.array(y_pred)
        # Opcional: netegem igual que al gràfic (mínim 1 i enters)
        df_comp[f"Pred_{name}"] = np.clip(arr, 1, None).round().astype(int)
        
    # 3. Mostrem per pantalla (per exemple, les 15 primeres files)
    # Això et filtrarà i mostrarà només les que estan en el Top 100
    print(df_comp[df_comp["Real"] <= 1000].to_string(index=False))
    """
    #Graphics
    #plot_rankings(y_test, prediccions)
    #plot_NDGC_lineplot(y_test, prediccions)
    plot_metrics_by_percentage(resultats_percentatges)


if __name__=="__main__":
    main()

