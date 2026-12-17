# RUN THE SYSTEM 

## NEW: LIVE demonstration 
Please refer to this link for live demo: [https://651e-2001-df0-2ed-4170-2e4d-54ff-fe45-c99.ngrok-free.app ](https://4f49-2001-df0-2ed-4170-2e4d-54ff-fe45-c99.ngrok-free.app/)

Please refer to this link for live demo: 

## Demonstration video: 
Link: https://www.youtube.com/watch?v=IoUjdXixt40 

## Data preparation.   
- Download the database from Mocheg: https://github.com/PLUM-Lab/Mocheg. Two requires compnents are: *Corpus3.csv* -- containning the text evidence, and *images/* directory containing image evidence.  
- Config the path to the evidence in the end2end/config.py file, params EVIDENCE_DB and IMAGE_DB. 
- Put the HuggingFace access token to HF_TOKEN in end2end/config.py file.  

## Enviroments:
- Transformers (newest version is better)    
- Flask.  
- Pytorch  
- BitAndBytes (for quantization).  

## Run the system   
Run the python commandlines: 
```
cd falcon/ 
CUDA_VISIBLE_DEVICES=0 flask run --debug.    
```

## Model weight:
+ Summary: https://huggingface.co/sonlam1102/falcon_summary_evidence
+ Augmentation: https://huggingface.co/sonlam1102/falcon_augmentation_vision    
+ Verification: https://huggingface.co/sonlam1102/falcon_verify_vision   
+ Verification (text-only): https://huggingface.co/sonlam1102/falcon_verify_text   
+ Explanation: https://huggingface.co/sonlam1102/falcon_explanation_vision   
+ Explanation (text-only): https://huggingface.co/sonlam1102/falcon_explanation_text   

## FINE-TUNE THE LLMS
TBA 

# Publication 
tba 
