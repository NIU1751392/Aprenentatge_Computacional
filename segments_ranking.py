import pandas as pd
import numpy as np

from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import mean_absolute_error, ndcg_score

#DEFINIM ELS SEGMENT
def avalua_per_segments(y_test,predictions,max_rank):
    bins = [0, 100, 300, 600, np.inf]
    labels = [
        "Top 100",
        "101-300",
        "301-600",
        "601+"
    ]

    y_test=np.asarray(y_test).ravel()

    segments = pd.cut(
        y_test,
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    #Relevancia globaL: pos 1=millor
    relevance=1-((y_test-1)/(max_rank-1))
    resultat=[]

    for model_name,y_pred in predictions.items():
        y_pred=np.asarray(y_pred).ravel()

        for segment in labels:
            mask=np.asarray(segments == segment)

            real = y_test[mask]
            predicted = y_pred[mask]
            relevance_group = relevance[mask]

            if len(real) == 0: continue

            mae = mean_absolute_error(real,predicted)

            if len(real)>=2:
                spearman=spearmanr(real,predicted).statistic

                kendall=kendalltau(real,predicted).statistic

                ndcg=ndcg_score([relevance_group],[-predicted])

            else:
                spearman = np.nan
                kendall = np.nan
                ndcg = np.nan

            resultat.append({
                "Model": model_name,
                "Segment": segment,
                "N": len(real),
                "MAE": mae,
                "Spearman": spearman,
                "Kendall": kendall,
                "NDCG": ndcg
            })

    return pd.DataFrame(resultat)