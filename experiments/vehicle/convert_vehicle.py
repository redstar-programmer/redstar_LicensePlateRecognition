from pathlib import Path
import sys
PROJECT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(PROJECT/'.vehicle_build'))
import torch
import timm
p=PROJECT/'models'/'vehicles'
d=torch.load(p/'vehicle_classifier.pth',map_location='cpu',weights_only=True)
print(d.keys(),d['model_state']['classifier.weight'].shape)
print(str(d.get('class_mapping'))[:180])
model=timm.create_model("efficientnet_b4",pretrained=False,num_classes=8949)
model.load_state_dict(d['model_state'])
model.eval()
torch.set_num_threads(4)
torch.onnx.export(model,torch.rand(1,3,380,380),str(p/'classifier.onnx'),dynamo=False,opset_version=17,input_names=['vehicle'])
