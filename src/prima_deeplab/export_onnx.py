import torch
from torchvision.models.segmentation import deeplabv3_resnet50

NUM_CLASSES = 2  # change this

model = deeplabv3_resnet50(weights=None, num_classes=NUM_CLASSES)

checkpoint = torch.load(
    "final_deeplabv3_footpath.pth",
    map_location="cpu"
)

model.load_state_dict(checkpoint, strict=False)
model.eval()

dummy = torch.randn(1,3,512,512)

torch.onnx.export(
    model,
    dummy,
    "deeplabv3.onnx",
    export_params=True,
    opset_version=17,
    do_constant_folding=True,
    input_names=["input"],
    output_names=["output"],
    dynamic_axes={
        "input":{0:"batch"},
        "output":{0:"batch"}
    }
)