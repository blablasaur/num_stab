import pandas as pd
import tqdm 
import librosa
import torch
from transformers.models import WhisperProcessor, WhisperModel
import dvc.api as api 
from pathlib import Path    
import numpy as np
params = api.params_show()




processor = WhisperProcessor.from_pretrained(params["model"]["model_card"])
model = WhisperModel.from_pretrained(params["model"]["model_card"])




audios = [np.random.rand(np.random.randint(400, 1000)) for _ in range(10)]

inputs = processor(audios , sampling_rate=16000,return_tensors="pt", padding="max_length", max_length=1000,return_attention_mask=True)
print(inputs.input_features.shape) # 10, 80, 6



with torch.no_grad():

    hidden_states = model.encoder(inputs.input_features,attention_mask=inputs.attention_mask).last_hidden_state.to(torch.float64)[0]
f64_hidden_states= df.apply(get_hidden_rep,hidden_states=hidden_states,axis="columns").aggregate(np.stack)
representations.append(f64_hidden_states)