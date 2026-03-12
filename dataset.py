from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def get_cifar10_dataloader(batch_size=128, num_workers=4, image_size=32):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomHorizontalFlip(),  #随机左右翻转
        transforms.ToTensor(),                  # 把像素值从[0,255]变成[0, 1]，同时维度也会从常见图像格式 H × W × C 变成 PyTorch 用的 C × H × W
        transforms.Lambda(lambda x: x * 2.0 - 1.0),  # 把像素范围从 [0,1] 再映射到 [-1,1]
    ])

    dataset = datasets.CIFAR10(
        root="./data",
        train=True,
        download=False,
        transform=transform
    )

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,  #打乱数据集顺序
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True  #如果最后剩下的数据不够凑成一个完整 batch，就直接丢掉
    )
    return loader