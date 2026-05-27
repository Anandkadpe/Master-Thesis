import torch
import segmentation_models_pytorch as smp
import torch.optim as optim
from torch import nn
from losses import DiceBCELoss,FocalTverskyBCELoss, DiceLoss, FocalTverskyLoss
from segmentation_models_pytorch.losses import TverskyLoss, DiceLoss, JaccardLoss

#device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

#
def gn(num_channels):
    groups = min(32, num_channels)
    return nn.GroupNorm(groups, num_channels)


unet_model = smp.DeepLabV3Plus(
    encoder_name="resnet34",
    encoder_weights=None,
    in_channels=3,
    classes=1,
    activation=None,
)

def freeze_batchnorm(unet_model):
    for m in unet_model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            m.eval()
            for param in m.parameters():
                param.requires_grad = False


#Load ImageNet pretrained encoder weights
encoder_weights_path = r"C:\Users\kadpan1\Master Thesis\Kink_Points_detector\resnet34-333f7ec4.pth"

state = torch.load(
    encoder_weights_path,
    map_location="cpu",
    weights_only=False  
)

unet_model.encoder.load_state_dict(state, strict=False)
print("ImageNet pretrained encoder loaded")

unet_model = unet_model.to(device)

#Loss function
loss_fn = FocalTverskyBCELoss()

#ADAMW OPTIMIZER WITH COSINE ANNEALING LR SCHEDULER
optimizer = optim.AdamW(
    unet_model.parameters(),
    lr=1e-4,
    weight_decay=1e-4,
    betas=(0.9, 0.999),
    eps=1e-8
)

cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=20, 
    eta_min=1e-6
)
