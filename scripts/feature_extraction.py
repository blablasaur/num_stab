from transformers.models import WhisperProcessor, WhisperModel
import torch
import librosa 
import pandas as pd
import dvc.api as api 
from pathlib import Path
import numpy as np
import tqdm
import logging
params = api.params_show()
prepared_data = pd.read_csv(params["data"]["data_prep_output_path"])
model_card = params["model"]["model_card"]
model = WhisperModel.from_pretrained(model_card)
processor = WhisperProcessor.from_pretrained(model_card)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

#groupby by file_path 
#for eah file path run model get hidden states
#mean pooling get hstate for each word time stamp 


def get_index_from_time_stamp(time_stamp, nb_samples,duration):
    return int(time_stamp * nb_samples / duration)

def get_hidden_rep(ser : pd.Series, hidden_states:torch.Tensor):
    onset = ser["onset"]
    offset = ser["offset"]
    start = get_index_from_time_stamp(onset,hidden_states.shape[0],duration)
    end = get_index_from_time_stamp(offset,hidden_states.shape[0],duration)
    span = hidden_states[start:end,:]
    return span.mean(dim=0).numpy()
dataframes = []
representations = []
for file_path, df in tqdm.tqdm(prepared_data.groupby("wav_file_path")):
    audio, sr = librosa.load(Path(file_path),sr=16000)
    duration = len(audio) / sr
    inputs = processor(audio=audio,sampling_rate=sr,return_tensors="pt")
    with torch.no_grad():

        hidden_states = model.encoder(inputs.input_features).last_hidden_state.to(torch.float64)[0]
    f64_hidden_states= df.apply(get_hidden_rep,hidden_states=hidden_states,axis="columns").aggregate(np.stack)
    representations.append(f64_hidden_states)


    

np.save(Path(params["data"]["feature_extraction_output_path"]).as_posix(),arr=np.concat(representations,axis=0))
logger.info("Successfully extracted f64 hidden states ")
# No batch processing because padding issues (when using processor the padding value goes to 18 rather than the 3000 specified via tha max_length arg)