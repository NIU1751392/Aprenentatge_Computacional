from data import load_data
from preprocessing import *

from models import get_models
from metrics import evaluate_ranking

from segments_ranking import avalua_per_segments
from graphics import (plot_rankings, plot_metrics_by_percentage, plot_segments_metrics, plot_importance)

import pandas as pd
import numpy as np
from sklearn.base import clone
from sklearn.inspection import permutation_importance


def main():
    df = load_data()

    X,y = prepare_data(df) 

    X_train, X_test, y_train, y_test = split_data(X,y)

    print("Train:", X_train.shape)
    print("Test:", X_test.shape)

    models=get_models()

    #EXPERIMENT 1: RENDIMENT SEGONS EL PERCENTATGE
    #-----------------------------------------------
    percentatges = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    resultats_percentatges = {}

    # Convertimos los datos a arrays para poder seleccionar muestras
    X_train_np = X_train.to_numpy()
    y_train_np = y_train.to_numpy()

    #Una mateixa selecció de mostres per a tots els models
    rng = np.random.default_rng(42)
    index_aleatoris = rng.permutation(len(X_train))

    #Entrenem i avaluem cada model
    for name, model in models.items():
        resultats_percentatges[name] = {}

        for percentatge in percentatges:

            # Número de muestras que utilizaremos
            n = max(1, int(len(X_train) * percentatge / 100))

            index = index_aleatoris[:n]

            X_subset = X_train_np[index]
            y_subset = y_train_np[index]

            # Entrenamos el modelo
            model_actual = clone(model)
            model_actual.fit(X_subset, y_subset)

            # Predecimos sobre el mismo conjunto de test
            y_pred = model_actual.predict(X_test)

            # Calculamos las métricas
            scores = evaluate_ranking(y_test.to_numpy(), y_pred)

            resultats_percentatges[name][percentatge] = scores
            
            """
            CREC QUE AIXO ES POT ELIMINAR
            model.fit(X_train, y_train)
            y_pred=model.predict(X_test)

            scores=evaluate_ranking(y_test.to_numpy(),y_pred)
            resultats[name]=scores

            # Guardem les prediccions
            prediccions[name] = y_pred"""
            print(name, percentatge, scores)

    print("\nRANKING EVALUATION RESULTS")
    print("-" * 50)

    """for model_name, scores in resultat.items():

        print(f"\n{model_name}")

        for metric, value in scores.items():
            print(f"{metric}: {value:.4f}")"""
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
    plot_metrics_by_percentage(resultats_percentatges)


    #EXPERIMENT 2: ANALISI PER SEGMENTS
    #-----------------------------------------------
    print("\nENTRENAMENT COMPLET PER ANALISI DE SEGMENTS")
    print("-" * 50)

    prediccions = {}
    resultats_importancia={}

    for name, model in models.items():
        model_actual = clone(model)
        model_actual.fit(X_train, y_train)
        y_pred = model_actual.predict(X_test)
        prediccions[name] = y_pred
            
        # Calcular importancia de los indicadores
        importancia = permutation_importance(
            model_actual,
            X_test,
            y_test,
            n_repeats=30,
            random_state=42,
            scoring="neg_mean_absolute_error"
        )
        # Guardar resultados
        tabla_importancia = pd.DataFrame({
            "Indicador": X_test.columns,
            "Importancia": importancia.importances_mean,
            "Desviacion": importancia.importances_std
        })
        tabla_importancia = tabla_importancia.sort_values(
            by="Importancia",
            ascending=False
        )
        resultats_importancia[name] = tabla_importancia

    # Mostrar resultados
    print("\nIMPORTANCIA DE LOS INDICADORES")
    print("-" * 50)
    for name, tabla in resultats_importancia.items():
        print(f"\nModelo: {name}")
        print(tabla.to_string(index=False))
    plot_importance(resultats_importancia)


    # Avaluar les prediccions per segments: Cridem a la funcio
    resultats_segments = avalua_per_segments(
        y_test, prediccions, max_rank=y_test.max())

    """"
    print("\nRESULTATS PER SEGMENTS")
    print("-" * 50)
    print(resultats_segments.to_string(index=False))
    """
    plot_rankings(y_test, prediccions)
    plot_segments_metrics(resultats_segments)





if __name__=="__main__":
    main()

