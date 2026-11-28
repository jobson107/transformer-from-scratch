import json
from pathlib import Path


Data_dir=Path(__file__).resolve().parent 
train_path =Data_dir/"train.jsonl"
val_path =Data_dir/"val.jsonl"
test_path =Data_dir/"test.jsonl"

def load_dataset(file_path):
  data=[]
  with open (file_path,"r",encoding="utf-8") as file :
    for line in file:
      if  line.strip():
        
        record = json.loads(line)
      data.append(record)
  return data 
  
def load_all_datasets():
  train_data = load_dataset(train_path)
  val_data = load_dataset(val_path)
  test_data = load_dataset(test_path)
  return train_data,val_data,test_data


   

