import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN3D(nn.Module):
    def __init__(self, in_channels, out_channels, num_feat, bias=True, num_layers=4):
        """Baseline CNN architecture
            Outputs of shape out_channelsx1x1x1

        Args:
            in_channels ([type]): [channels of input]
            out_channles ([type]): [output size]
            num_feat ([type]): [feature channels of 1st conv]
        """
        super(CNN3D, self).__init__()

        self.l1 = nn.Sequential(nn.Conv3d(in_channels, num_feat, kernel_size=3, stride=2, bias=bias),
                                nn.Conv3d(num_feat, num_feat, kernel_size=3, stride=2, padding=1, bias=bias),
                                nn.BatchNorm3d(num_feat),
                                nn.ReLU())
        self.l2 = nn.Sequential(nn.Conv3d(num_feat, num_feat*2, kernel_size=3, stride=2, padding=1, bias=bias),
                                nn.Conv3d(num_feat*2, num_feat*2, kernel_size=3, stride=2, padding=1, bias=bias),
                                nn.BatchNorm3d(num_feat*2),
                                nn.ReLU())
        self.l3 = nn.Sequential(nn.Conv3d(num_feat*2, num_feat*4, kernel_size=3, stride=2, padding=1, bias=bias),
                                nn.Conv3d(num_feat*4, num_feat*4, kernel_size=3, stride=2, padding=1, bias=bias),
                                nn.BatchNorm3d(num_feat*4),
                                nn.ReLU())
        self.l4 = nn.Sequential(nn.Conv3d(num_feat*4, out_channels, kernel_size=3, stride=2, padding=1, bias=bias),
                                nn.Conv3d(out_channels, out_channels, kernel_size=3, stride=2, padding=1, bias=bias),
                                nn.BatchNorm3d(out_channels),
                                nn.ReLU())

        self.z_dim = out_channels

    def forward(self, x):
        out = self.l1(x)
        out = self.l2(out)
        out = self.l3(out)
        out = self.l4(out)
        return out

    def features(self, x):
        out = []
        out.append(self.l1(x))
        out.append(self.l2(out[-1]))
        out.append(self.l3(out[-1]))
        out.append(self.l4(out[-1]))
        return out


class BCNN3D(nn.Module):
    def __init__(self, in_channels, out_channels, num_feat, bias=True, num_layers=4):
        """Baseline CNN architecture
            Outputs of shape out_channelsx1x1

        Args:
            in_channels ([type]): [channels of input]
            out_channles ([type]): [output size]
            num_feat ([type]): [feature channels of 1st conv]
        """
        super(BCNN3D, self).__init__()

        layers = [nn.Conv3d(in_channels, num_feat, kernel_size=4, stride=2, padding=1, bias=bias)]
        print(range(num_layers - 2))
        for i in range(num_layers - 2):
            layers.append(nn.Sequential(nn.BatchNorm3d(num_feat), nn.ReLU(),
                                        nn.Conv3d(num_feat, num_feat * 2, kernel_size=4, stride=2, padding=1,
                                                  bias=bias)))
            num_feat = num_feat * 2
        layers.append(
            nn.Sequential(nn.BatchNorm3d(num_feat), nn.ReLU(), nn.Conv3d(num_feat, out_channels, 3, 1, 0, bias=bias)))

        self.layers = nn.ModuleList(layers)

        self.z_dim = out_channels

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if i == 0:
                out = layer(x)
            else:
                out = layer(out)
        return out

    def features(self, x):
        out = []
        out.append(self.l1(x))
        out.append(self.l2(out[-1]))
        return out


def _prediction_mlp(in_dims: int,
                    h_dims: int,
                    out_dims: int) -> nn.Sequential:
    """Prediction MLP. The original paper's implementation has 2 layers, with
    BN applied to its hidden fc layers but no BN or ReLU on the output fc layer.
    Note that the hidden dimensions should be smaller than the input/output
    dimensions (bottleneck structure). The default implementation using a
    ResNet50 backbone has an input dimension of 2048, hidden dimension of 512,
    and output dimension of 2048
    Args:
        in_dims:
            Input dimension of the first linear layer.
        h_dims:
            Hidden dimension of all the fully connected layers (should be a
            bottleneck!)
        out_dims:
            Output Dimension of the final linear layer.
    Returns:
        nn.Sequential:
            The projection head.
    """
    l1 = nn.Sequential(nn.Linear(in_dims, h_dims),
                       nn.BatchNorm1d(h_dims),
                       nn.ReLU(inplace=True))

    l2 = nn.Linear(h_dims, out_dims)

    prediction = nn.Sequential(l1, l2)
    return prediction

def _get_nnclr_projection_head(num_ftrs: int, h_dims: int, out_dim: int, num_layers: int = 3):
    """Returns a 2-layer projection head.
    """
    l1 = nn.Sequential(nn.Linear(num_ftrs, h_dims),
                       nn.BatchNorm1d(h_dims),
                       nn.ReLU(inplace=True))

    l2 = nn.Sequential(nn.Linear(h_dims, h_dims),
                       nn.BatchNorm1d(h_dims),
                       nn.ReLU(inplace=True))

    l3 = nn.Sequential(nn.Linear(h_dims, out_dim),
                       nn.BatchNorm1d(out_dim))

    if num_layers == 3:
        projection = nn.Sequential(l1, l2, l3)
    elif num_layers == 2:
        projection = nn.Sequential(l1, l3)
    else:
        raise NotImplementedError("Only MLPs with 2 and 3 layers are implemented.")

    return projection


class MLP(nn.Module):
    def __init__(self, dim_in, dim_out, hidden_dims=[20], non_lin=torch.nn.ReLU, bn=False):
        super(MLP, self).__init__()
        layers = [nn.Linear(dim_in, hidden_dims[0])]
        for i in range(len(hidden_dims)-1):
            if bn:
                layers.append(nn.BatchNorm1d(hidden_dims[i]))
            layers.append(non_lin())
            layers.append(nn.Linear(hidden_dims[i], hidden_dims[i+1]))
        if bn:
            layers.append(nn.BatchNorm1d(hidden_dims[-1]))
        layers.append(non_lin())
        layers.append(nn.Linear(hidden_dims[-1], dim_out))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        z = self.layers(x)
        return z


class ResNet_Encoder(nn.Module):
    def __init__(self, base_model="resnet50", cifar_stem=True, channels_in=4):
        """obtains the ResNet for use as an Encoder, with the last fc layer
        exchanged for an identity

        Args:
            base_model (str, optional): [description]. Defaults to "resnet50".
            cifar_stem (bool, optional): [input resolution of 32x32]. Defaults to True.
            channels_in (int, optional): [description]. Defaults to 3.
        """
        super(ResNet_Encoder, self).__init__()
        self.resnet_dict = {"resnet18": ResNet18(),
                            "resnet34": ResNet34(),
                            "resnet50": ResNet50()}

        self.resnet = self._get_basemodel(base_model)

        if cifar_stem:
            conv1 = nn.Conv3d(channels_in, 64, kernel_size=3, stride=1, padding=1, bias=False)
            nn.init.kaiming_normal_(conv1.weight, mode='fan_out', nonlinearity='relu')
            self.resnet.conv1 = conv1
            self.resnet.maxpool = nn.Identity()
        elif channels_in != 3:
            conv1 = nn.Conv3d(channels_in, 64, kernel_size=7, stride=2, padding=3,
                               bias=False)
            nn.init.kaiming_normal_(conv1.weight, mode='fan_out', nonlinearity='relu')
            self.resnet.conv1 = conv1
        self.resnet.fc = nn.Identity()
        if base_model == 'resnet18' or base_model == 'resnet34' or base_model == 'resnet50':
            self.z_dim = 512
        else:
            self.z_dim = 2048

    def forward(self, x):
        return self.resnet(x)

    def _get_basemodel(self, model_name):
        try:
            model = self.resnet_dict[model_name]
            print("Feature extractor:", model_name)
            return model
        except KeyError:
            raise ValueError("Invalid model name. Check the config file and pass one of: resnet18 or resnet50")


### ResNet following https://github.com/kuangliu/pytorch-cifar/blob/master/models/resnet.py
'''
Reference:
[1] Kaiming He, Xiangyu Zhang, Shaoqing Ren, Jian Sun
    Deep Residual Learning for Image Recognition. arXiv:1512.03385
'''
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv3d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class Bottleneck(nn.Module):
    expansion = 4

    def __init__(self, in_planes, planes, stride=1):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv3d(in_planes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm3d(planes)
        self.conv2 = nn.Conv3d(planes, planes, kernel_size=3,
                               stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(planes)
        self.conv3 = nn.Conv3d(planes, self.expansion *
                               planes, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm3d(self.expansion*planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion*planes:
            self.shortcut = nn.Sequential(
                nn.Conv3d(in_planes, self.expansion*planes,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm3d(self.expansion*planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=20):
        super(ResNet, self).__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv3d(3, 64, kernel_size=3,
                               stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.fc = nn.Linear(512*block.expansion, num_classes)
        if num_blocks[3] == 2:
            self.z_dim = 512
        else:
            self.z_dim = 2048

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1]*(num_blocks-1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool3d(out, 4)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


def ResNet18():
    return ResNet(BasicBlock, [2, 2, 2, 2])


def ResNet34():
    return ResNet(BasicBlock, [3, 4, 6, 3])


def ResNet50():
    return ResNet(Bottleneck, [3, 4, 6, 3])


def ResNet101():
    return ResNet(Bottleneck, [3, 4, 23, 3])


def ResNet152():
    return ResNet(Bottleneck, [3, 8, 36, 3])


## VGG 3D following https://github.com/kuangliu/pytorch-cifar/blob/master/models/vgg.py#L21
'''VGG11/13/16/19 3D in Pytorch.'''

cfg = {
    'VGG11': [64, 'M', 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG13': [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M'],
    'VGG16': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 'M', 512, 512, 512, 'M', 512, 512, 512, 'M'],
    'VGG19': [64, 64, 'M', 128, 128, 'M', 256, 256, 256, 256, 'M', 512, 512, 512, 512, 'M', 512, 512, 512, 512, 'M'],
}


class VGG(nn.Module):
    def __init__(self, vgg_name, in_channels, out_channels: int = 256):
        super(VGG, self).__init__()
        self.features = self._make_layers(cfg[vgg_name], in_channels)
        self.z_dim = out_channels

    def forward(self, x):
        out = self.features(x)
        out = out.view(out.size(0), -1)
        return out

    def _make_layers(self, cfg, in_channels):
        layers = []
        for x in cfg:
            if x == 'M':
                layers += [nn.MaxPool3d(kernel_size=2, stride=2)]
            else:
                layers += [nn.Conv3d(in_channels, x, kernel_size=3, padding=1),
                           nn.BatchNorm3d(x),
                           nn.ReLU(inplace=True)]
                in_channels = x
        layers += [nn.AvgPool3d(kernel_size=1, stride=1)]
        return nn.Sequential(*layers)
