import numpy as np
import pandas as pd 
import dvc.api as api 
from pathlib import Path

params = api.params_show()


f64_data : np.ndarray = np.load(Path(params["data"]["feature_extraction_output_path"]))


def symmetric_quantization(x: np.ndarray):
    x_min = x.min()
    x_max = x.max()

    alpha, beta = 0, 255

    scale = (x_max - x_min) / (beta - alpha)

    q = np.round(x / scale)

    q = np.clip(q, alpha, beta).astype(np.uint8)

    return q



q8_data = symmetric_quantization(f64_data)


 
if not Path(params["output_folders"]["precision_conversion_out"]).exists():
    Path(params["output_folders"]["precision_conversion_out"]).mkdir(parents=True)
np.save(Path(params["data"]["q8_embeddings"]).as_posix(),arr=q8_data.astype(np.uint8))
np.save(Path(params["data"]["f32_embeddings"]).as_posix(),arr=f64_data.astype(np.float32))
np.save(Path(params["data"]["f16_embeddings"]).as_posix(),arr=f64_data.astype(np.float16))
  
