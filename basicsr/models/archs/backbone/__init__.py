
from basicsr.models.archs.backbone import resnet, mobilenet


def build_backbone(backbone):
    if backbone == 'resnet':
        return resnet.resnet101()
    elif backbone == 'mobilenet':
        return mobilenet.MobileNetV2()
    else:
        raise NotImplementedError
