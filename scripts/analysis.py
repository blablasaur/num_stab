import pandas as pd
import dvc.api as api
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
import json 
import numpy as np

params = api.params_show()
intra_distances = pd.read_csv(Path(params["data"]["intra_distances"]).as_posix())
inter_distances = pd.read_csv(Path(params["data"]["inter_distances"]).as_posix())

EMBEDDINGS_SIZE = json.load(open(Path(params["data"]["embeddings_size"]).as_posix(),"r"))["dataset_size"]




# metrics 
def get_inter_intra_ratio(distances:pd.DataFrame):
    means = distances.groupby("type").mean()
    return means.loc["inter"] / means.loc["intra"] 

def get_time_sum(distances:pd.DataFrame):
    time_cols = [col for col in distances.columns if "time" in col]
    return distances[time_cols].sum()



bytes = {"f64": 8, "f32": 4, "f16": 2, "q8": 1}


inter_distances["type"] = "inter"
intra_distances["type"] = "intra"

distances = pd.concat([inter_distances.reset_index(),intra_distances.reset_index()],axis=0)

metrics_dict = {col :  {
    "inter_intra_ratio" : get_inter_intra_ratio(distances)[col],
    "time_sum" : get_time_sum(distances)[f"{col}_time"],
    "mean_inter" : distances[distances["type"] == "inter"][col].mean(),
    "mean_intra" : distances[distances["type"] == "intra"][col].mean(),
    "disk_usage": EMBEDDINGS_SIZE * bytes[col] / 1e6 # in megabytes (we have 2633088 embeddings in total)
} for col in ["f64","f32","f16","q8"]}

if not Path(params["output_folders"]["analysis_metrics"]).exists():
    Path(params["output_folders"]["analysis_metrics"]).mkdir(parents=True)

with open(Path(params["data"]["metrics"]).as_posix(),"w") as f:
    json.dump(metrics_dict,f)



# Plots 
if not Path(params["output_folders"]["analysis_plots"]).exists():
    Path(params["output_folders"]["analysis_plots"]).mkdir(parents=True)

sns.kdeplot(data=inter_distances[[col for col in inter_distances.columns if "time" not in col ]], multiple="stack")



#DTYPE COMPARISON PLOTS
#InTRA 
ax = sns.kdeplot(data=intra_distances[[col for col in intra_distances.columns if "time" not in col ]], multiple="layer",fill=True)
ax.set_title("Intra Distances for different dtypes")
ax.set_xlabel("Cosine distance")
ax.get_figure().savefig(Path(params["output_folders"]["analysis_plots"]).joinpath("intra_distances_kde.png"))
plt.close()
ax = sns.kdeplot(data=inter_distances[[col for col in inter_distances.columns if "time" not in col ]], multiple="layer",fill=True)
ax.set_xlabel("Cosine distance")
ax.set_title("Inter Distances for different dtypes")
ax.get_figure().savefig(Path(params["output_folders"]["analysis_plots"]).joinpath("inter_distances_kde.png"))
plt.close()


#INTER vs INTRA PLOTS for each dtype


fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharey=True)
dtypes = ["f64", "f32", "f16", "q8"]

for ax, dtype in zip(axes.flat, dtypes):
    sns.violinplot(data=distances,x=dtype,hue="type",fill=True,ax=ax)
    ax.set_title(dtype)
    ax.set_xlabel("Cosine distance")

fig.suptitle("Inter/Intra comparisons for each dtype", fontsize=16)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(Path(params["output_folders"]["analysis_plots"]).joinpath("inter_intra_comparison.png"))




