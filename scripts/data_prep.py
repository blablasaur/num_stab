import praatio.textgrid as tg
import pandas as pd
import dvc.api  as api 
from pathlib import Path
import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)





def get_dataframe_from_text_grid(text_grid : tg.Textgrid, speaker_id,file_path) -> pd.DataFrame:
    for interval_tier in text_grid:
        if interval_tier.name == "words":
            break
    if interval_tier.name != "words":
        raise ValueError("The text grid object doesn't have a phones section")
    entries = interval_tier.entries
    dataframe =  pd.DataFrame(
        [{"word":entry.label,
          "onset":entry.start,
          "offset": entry.end} for entry in entries]
    )
    dataframe["speaker_id"] = speaker_id
    dataframe["wav_file_path"] = file_path
    return dataframe


params = api.params_show()
data_folder = Path(params["data"]["text_grid_folder"])
output_path = Path(params["data"]["data_prep_output_path"])


#iterate over speakers , iterate over textgrids get dataframe per text_grid percolate and aggregate 
text_grid_paths = data_folder.glob("*")
dataframes = []
for path in text_grid_paths: #Iterating over speakers

    speaker = path.stem
    text_grids = path.glob("*.TextGrid")
    text_files = path.glob("*.txt")
    
    for (text_grid_path,text_file_path) in zip(text_grids,text_files): #Iterating over sentences 
        text_grid = tg.openTextgrid(text_grid_path,includeEmptyIntervals=False)
        
        file_path = text_grid_path.as_posix().replace(".TextGrid",".wav")
        
        dataframe = get_dataframe_from_text_grid(text_grid,speaker_id=speaker,file_path=file_path)
        dataframes.append(dataframe)
    logger.info(msg=f"finished iterating over textgrid files of speaker {speaker}")
output = pd.concat(dataframes)

output.to_csv(output_path.as_posix(),index=False)




