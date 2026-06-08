from __future__ import print_function
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
from utils import Net
from torchvision import datasets, transforms
from torch.optim.lr_scheduler import StepLR, MultiStepLR

from models import *
from models.vgg import get_vgg_model
from models.resnet import ResNet18
from utils import *

# 注意修改测试的数据集 第86行
def train(args, model, device, train_loader, optimizer, criterion, epoch):
    model.train()
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        #loss = F.nll_loss(output, target)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        if batch_idx % args.log_interval == 0:
            logger.info('Train Epoch: {} [{}/{} ({:.0f}%)]\tLoss: {:.6f}'.format(
                epoch, batch_idx * len(data), len(train_loader.dataset),
                100. * batch_idx / len(train_loader), loss.item()))


def test(args, model, device, test_loader, criterion):
    num_classes = get_num_classes_for_dataset(args.dataset)
    class_correct = list(0. for i in range(num_classes))
    class_total = list(0. for i in range(num_classes))
    if args.dataset.lower() in ("emnist", "mnist"):
        classes = [str(i) for i in range(10)]
    elif args.dataset.lower() == "fashionmnist":
        classes = ('T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Boot')
    elif args.dataset.lower() in ("cifar100", "gtsrb", "cub100", "cub-100"):
        classes = [str(i) for i in range(num_classes)]
    else:
        classes = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
        target_class = 2

    model.eval()
    test_loss = 0
    correct = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            c = (predicted == target).squeeze()

            #test_loss += F.nll_loss(output, target, reduction='sum').item()  # sum up batch loss
            test_loss = criterion(output, target).item()
            pred = output.argmax(dim=1, keepdim=True)  # get the index of the max log-probability
            correct += pred.eq(target.view_as(pred)).sum().item()

            for image_index in range(len(target)):
                label = target[image_index]
                class_correct[label] += c[image_index].item()
                class_total[label] += 1

    test_loss /= len(test_loader.dataset)

    display_classes = min(10, num_classes)
    for i in range(display_classes):
        if class_total[i] > 0:
            logger.info('Accuracy of %5s : %2d %%' % (
                classes[i], 100 * class_correct[i] / class_total[i]))

    logger.info('\nTest set: Average loss: {:.4f}, Accuracy: {}/{} ({:.0f}%)\n'.format(
        test_loss, correct, len(test_loader.dataset),
        100. * correct / len(test_loader.dataset)))


def main():
    # Training settings
    parser = argparse.ArgumentParser(description='PyTorch MNIST Example')
    parser.add_argument('--batch-size', type=int, default=64, metavar='N',
                        help='input batch size for training (default: 64)')
    parser.add_argument('--test-batch-size', type=int, default=1000, metavar='N',
                        help='input batch size for testing (default: 1000)')
    parser.add_argument('--epochs', type=int, default=14, metavar='N',
                        help='number of epochs to train (default: 14)')
    parser.add_argument('--lr', type=float, default=1.0, metavar='LR',
                        help='learning rate (default: 1.0)')
    parser.add_argument('--gamma', type=float, default=0.99, metavar='M',
                        help='Learning rate step gamma (default: 0.7)')

# 修改回来了数据集 ===============================================================================================================================
    parser.add_argument('--dataset', type=str, default='MNIST',
                        help='dataset to use during the training process')

    parser.add_argument('--model', type=str, default='LeNet',
                        help='model to use during the training process')
    parser.add_argument('--device', type=str, default='cuda',
                        help='device to set, can take the value of: cuda or cuda:x')
    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='disables CUDA training')
    parser.add_argument('--seed', type=int, default=1, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--log-interval', type=int, default=20, metavar='N',
                        help='how many batches to wait before logging training status')

    #parser.add_argument('--save-model', action='store_true', default=False,
    #                    help='For Saving the current Model')
    args = parser.parse_args()
    use_cuda = not args.no_cuda and torch.cuda.is_available()

    torch.manual_seed(args.seed)

    device = torch.device(args.device if use_cuda else "cpu")

    kwargs = {'num_workers': 1, 'pin_memory': True} if use_cuda else {}

    # prepare dataset
    # if args.dataset == "EMNIST":
    # 修改后的
    if args.dataset.lower() == "emnist":
        train_dataset = datasets.EMNIST('./data', split="digits", train=True, download=True,
                           transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize((0.1307,), (0.3081,))
                           ]))
        test_dataset = datasets.EMNIST('./data', split="digits", train=False, transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize((0.1307,), (0.3081,))
                           ]))

    elif args.dataset.lower() == "fashionmnist":
        train_dataset = datasets.FashionMNIST('./data', train=True, download=True,
                           transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize((0.2860,), (0.3530,))
                           ]))
        test_dataset = datasets.FashionMNIST('./data', train=False, download=True,
                           transform=transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize((0.2860,), (0.3530,))
                           ]))

    elif args.dataset.lower() == "cifar10":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])

        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
        ])



        train_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=True, download=True, transform=transform_train)

        test_dataset = torchvision.datasets.CIFAR10(
            root='./data', train=False, download=True, transform=transform_test)

    elif args.dataset.lower() == "cifar100":
        transform_train = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
        ])
        train_dataset = torchvision.datasets.CIFAR100(
            root='./data', train=True, download=True, transform=transform_train)
        test_dataset = torchvision.datasets.CIFAR100(
            root='./data', train=False, download=True, transform=transform_test)
    elif args.dataset.lower() == "gtsrb":
        transform_train = get_rgb32_transforms("gtsrb", train=True)
        transform_test = get_rgb32_transforms("gtsrb", train=False)
        train_dataset = GTSRB_truncated('./data', train=True, download=True, transform=transform_train)
        test_dataset = GTSRB_truncated('./data', train=False, download=True, transform=transform_test)
    elif args.dataset.lower() in ("cub100", "cub-100"):
        transform_train = get_rgb32_transforms(args.dataset, train=True)
        transform_test = get_rgb32_transforms(args.dataset, train=False)
        train_dataset = CUB100_truncated('./data', train=True, transform=transform_train)
        test_dataset = CUB100_truncated('./data', train=False, transform=transform_test)

    num_classes = get_num_classes_for_dataset(args.dataset)

    train_loader = torch.utils.data.DataLoader(train_dataset,
        batch_size=args.batch_size, shuffle=True, **kwargs)
    test_loader = torch.utils.data.DataLoader(test_dataset,
        batch_size=args.test_batch_size, shuffle=True, **kwargs)

    if args.model == "LeNet":
        model = Net(num_classes=num_classes).to(device)
        optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
        scheduler = StepLR(optimizer, step_size=1, gamma=args.gamma)
    elif args.model in ("vgg9", "vgg11", "vgg13", "vgg16"):
        model = get_vgg_model(args.model, num_classes=num_classes).to(device)
        #model = VGG(args.model.upper()).to(device)
        if args.dataset.lower() == "cifar100":
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
            scheduler = MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)
        else:
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
            scheduler = MultiStepLR(optimizer, milestones=[e for e in [151, 251]], gamma=0.1)
    elif args.model == "resnet18":
        in_channels = get_input_channels_for_dataset(args.dataset)
        model = ResNet18(num_classes=num_classes, in_channels=in_channels).to(device)
        if args.dataset.lower() == "cifar100":
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
            scheduler = MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)
        else:
            optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
            scheduler = MultiStepLR(optimizer, milestones=[e for e in [151, 251]], gamma=0.1)

    criterion = nn.CrossEntropyLoss()

    
    for epoch in range(1, args.epochs + 1):
        train(args, model, device, train_loader, optimizer, criterion, epoch)
        test(args, model, device, test_loader, criterion)

        for param_group in optimizer.param_groups:
            logger.info(param_group['lr'])
        scheduler.step()

    if epoch % 5 == 0:
        torch.save(model.state_dict(), "./checkpoint/{}_{}_{}epoch.pt".format(args.dataset.lower(), args.model.lower(), args.epochs))


if __name__ == '__main__':
    main()
