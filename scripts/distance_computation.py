from time import perf_counter

from sklearn.metrics.pairwise import cosine_distances
import dvc.api as api 
import pandas as pd 
import numpy as np
from pathlib import Path
import json 
params = api.params_show()

f32_embeddings = np.load(Path(params["data"]["f32_embeddings"]).as_posix())
f16_embeddings = np.load(Path(params["data"]["f16_embeddings"]).as_posix())
q8_embedidngs = np.load(Path(params["data"]["q8_embeddings"]).as_posix())
f64_embedidngs = np.load(Path(params["data"]["feature_extraction_output_path"]))
metadata = pd.read_csv(Path(params["data"]["data_prep_output_path"]).as_posix())
print(f32_embeddings.shape)
print(f16_embeddings.shape)
print(q8_embedidngs.dtype)
embeddings = {"f64":f64_embedidngs,
              "f32":f32_embeddings,
              "f16":f16_embeddings,
              "q8":q8_embedidngs}
embeddings.keys()
def distances(metadata: pd.DataFrame, embeddings: dict):
    index = metadata.index.to_numpy()
    stats = {}
    for k, v in embeddings.items():
        start = perf_counter()
        distance_value = cosine_distances(v[index]).mean()
        elapsed = perf_counter() - start
        stats[k] = distance_value
        stats[f"{k}_time"] = elapsed
    return pd.Series(stats)
        
#INTRA Distances
intra_distances = metadata.groupby(["speaker_id","word"]).apply(distances,embeddings=embeddings)

#INTER Distances (for inter we only keep one representative of a given word spoken by a given speaker)
inter_metadata = metadata.drop_duplicates(subset=["speaker_id","word"],keep="first") # We also could have taken the average embedding for each (word,speaker) pair 
inter_index = inter_metadata.index
inter_embeddings = {k : v[inter_index] for (k,v) in embeddings.items()}
inter_metadata = inter_metadata.reset_index()
inter_distances = inter_metadata.groupby("word").apply(distances,embeddings=inter_embeddings)


if not Path(params["output_folders"]["distance_computation_out"]).exists():
    Path(params["output_folders"]["distance_computation_out"]).mkdir(parents=True)
inter_distances.to_csv(Path(params["data"]["inter_distances"]).as_posix(),index=False)
intra_distances.to_csv(Path(params["data"]["intra_distances"]).as_posix(),index=False)
DATASET_SIZE = f32_embeddings.size
with open(Path(params["data"]["embeddings_size"]).as_posix(),"w") as f:
    json.dump({"dataset_size":DATASET_SIZE},f)