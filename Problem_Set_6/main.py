import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
import torch.nn.functional as F
from models import VGG, ResNet, ResNext
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import torch.nn as nn
import argparse
import torchvision
from torch.utils.data import DataLoader
import torch.optim as optim
import argparse
import time
from torch.utils.tensorboard import SummaryWriter

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def train(model, args,weight_path):
    '''
    Model training function
    input: 
        model: linear classifier or full-connected neural network classifier
        args: configuration
    '''
    print(f"使用的设备: {device}")
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4, nesterov=True)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-4)
    loss_function = nn.CrossEntropyLoss()
    model.to(device)
    batch_size = 32

    transform_train = transforms.Compose([
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomRotation(degrees=15),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    transform_val = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    full_train_dataset = torchvision.datasets.CIFAR10(
        root='./data', train=True, download=True, transform=transform_train
    )

    train_size = 45000
    val_size = 5000
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_train_dataset, [train_size, val_size]
    )

    val_dataset.dataset.transform = transform_val


    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )

    epoch_count = 50
    running_loss = 0.0

    current_time = time.strftime('%Y-%m-%d_%H-%M-%S', time.localtime())
    log_dir = f'./log/{current_time}'
    writer = SummaryWriter(log_dir)
    best_val_accuracy = 0.0

    for epoch in range(epoch_count):

        epoch_loss = 0
        model.train()
        for i, data in enumerate(train_loader, 0):
            inputs, labels = data[0].to(device), data[1].to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = loss_function(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            epoch_loss += loss.item()
            if i % 500 == 499:
                print(f'[{epoch + 1}, {i + 1:5d}] loss: {running_loss / 500:.3f}')
                running_loss = 0.0

        scheduler.step()


        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for data in val_loader:
                images, labels = data[0].to(device), data[1].to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_accuracy = 100 * val_correct / val_total

        train_correct = 0
        train_total = 0
        with torch.no_grad():
            for data in train_loader:
                images, labels = data[0].to(device), data[1].to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()

        train_accuracy = 100 * train_correct / train_total

        print(f'训练集准确率: {train_accuracy:.2f}% | 验证集准确率: {val_accuracy:.2f}%')

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), weight_path)
            model_name = model.__class__.__name__
            torch.save(model.state_dict(), f'{model_name}-best_val_epoch{epoch + 1}_acc{val_accuracy:.2f}.pth')
            print(f'  -> 最佳验证模型保存! 准确率: {val_accuracy:.2f}%')

        model.train()
        average_loss = epoch_loss / len(train_loader)
        writer.add_scalar('Loss/train', average_loss, epoch)
        writer.add_scalar('Accuracy/train', train_accuracy, epoch)
        writer.add_scalar('Accuracy/val', val_accuracy, epoch)

    writer.flush()
    writer.close()

    print(f'\n训练完成! 最佳验证准确率: {best_val_accuracy:.2f}%')
    # save checkpoint (Tutorial: https://pytorch.org/tutorials/recipes/recipes/saving_and_loading_a_general_checkpoint.html)



def test(model, args,weight_path):
        '''
        input: 
            model: linear classifier or full-connected neural network classifier
            args: configuration
        '''
        model.to(device)
        model.load_state_dict(torch.load(weight_path, weights_only=True))
        # create testing dataset
        transform = transforms.Compose(
            [transforms.ToTensor(),
             transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
        batch_size = 32
        test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        # create dataloader
        test_loader = DataLoader(
            test_dataset, batch_size=batch_size, shuffle=False, num_workers=2
        )
        # test
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            # forward
            for data in test_loader:
                images, labels = data[0].to(device), data[1].to(device)
                # images = nn.Flatten()(images)
                outputs = model(images)
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        print(f'Accuracy of the network on the 10000 test images: {100 * correct // total:.2f} %')

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='The configs')
    parser.add_argument('--run', type=str, default='test')
    parser.add_argument('--model', type=str, default='resnext')
    args = parser.parse_args()

    if args.model == 'vgg':
        model=VGG(num_classes=10)
        weight_path = './VGG.pth'
    elif args.model == 'resnet':
        model=ResNet(num_classes=10)
        weight_path = './ResNet.pth'
    elif args.model == 'resnext':
        model=ResNext(num_classes=10)
        weight_path = './ResNext.pth'
    else:
        raise AssertionError

    if args.run == 'train':
        train(model,args,weight_path)
    elif args.run == 'test':
        test(model,args,weight_path)
    else:
        raise AssertionError
    # train / test
