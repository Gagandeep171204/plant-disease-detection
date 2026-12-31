from torchvision import transforms as T

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def build_transforms(train=False, normalize=True):
    steps = [T.Resize((224, 224))]
    if train:
        steps.extend(
            [
                T.RandomHorizontalFlip(),
                T.RandomAffine(20, scale=(0.9, 1.1)),
                T.ColorJitter(0.15, 0.15),
            ]
        )
    steps.append(T.ToTensor())
    if normalize:
        steps.append(T.Normalize(MEAN, STD))
    return T.Compose(steps)
