"""
train.py -- Train a deep-learning image classifier on the Oxford 102 Flowers dataset.

Supports VGG and similar torchvision architectures via the --arch flag.
The pretrained feature extractor is frozen; only the custom classifier head
is trained with Adam and NLLLoss.

Usage example:
    python train.py --data_dir flowers --arch vgg16 --epochs 5 --gpu gpu
"""

import argparse
import torch
from torch import nn, optim
from torchvision import datasets, transforms, models
from collections import OrderedDict
from utils import saving_the_checkpoint


# ── Argument parsing ────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a flower image classifier and save a checkpoint."
    )
    parser.add_argument('--data_dir', action='store', default='flowers')
    parser.add_argument('--arch', dest='arch', default='vgg16',
                        help='Pretrained torchvision model (default: vgg16)')
    parser.add_argument('--learning_rate', dest='learning_rate', type=float,
                        default=0.001)
    parser.add_argument('--hidden_units', dest='hidden_units', type=int,
                        default=4096)
    parser.add_argument('--epochs', dest='epochs', type=int, default=5)
    parser.add_argument('--gpu', action='store', default='gpu',
                        help="'gpu' to use CUDA, anything else for CPU")
    parser.add_argument('--save_dir', dest='save_dir', action='store',
                        default='checkpoint.pth')
    return parser.parse_args()


# ── Training loop ───────────────────────────────────────────────────

def train(model, criterion, optimizer, data_loaders, epochs, gpu):
    """Run the training loop with periodic validation reporting.

    Every `print_every` training steps the model is evaluated on the full
    validation set and epoch-level metrics are printed.
    """
    steps = 0
    print_every = 25

    # Move model to device once before training starts
    device = torch.device('cuda' if gpu == 'gpu' and torch.cuda.is_available()
                          else 'cpu')
    model.to(device)

    print(f"Training on {device} for {epochs} epoch(s).")

    for e in range(epochs):
        model.train()
        running_loss = 0

        for inputs, labels in data_loaders[0]:
            steps += 1
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model.forward(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            if steps % print_every == 0:
                # Validation pass
                model.eval()
                valid_loss = 0
                valid_accuracy = 0

                with torch.no_grad():
                    for val_inputs, val_labels in data_loaders[1]:
                        val_inputs = val_inputs.to(device)
                        val_labels = val_labels.to(device)

                        val_outputs = model.forward(val_inputs)
                        batch_loss = criterion(val_outputs, val_labels)
                        valid_loss += batch_loss.item()

                        # Convert log-probabilities to probabilities
                        ps = torch.exp(val_outputs)
                        equality = (val_labels == ps.max(dim=1)[1])
                        valid_accuracy += equality.float().mean().item()

                n_val_batches = len(data_loaders[1])
                print(
                    f"Epoch {e+1}/{epochs}  |  "
                    f"Train Loss: {running_loss / print_every:.3f}  |  "
                    f"Val Loss: {valid_loss / n_val_batches:.3f}  |  "
                    f"Val Accuracy: {(valid_accuracy / n_val_batches) * 100:.2f}%"
                )
                running_loss = 0

                # Switch back to training mode
                model.train()


# ── Main entry point ────────────────────────────────────────────────

def main():
    args = parse_args()

    data_dir = args.data_dir

    # Data augmentation for training; deterministic resize/crop for val & test
    train_transforms = transforms.Compose([
        transforms.RandomRotation(30),
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    # Load datasets -- note: test & valid both use eval_transforms (no augmentation)
    train_data = datasets.ImageFolder(data_dir + '/train', transform=train_transforms)
    valid_data = datasets.ImageFolder(data_dir + '/valid', transform=eval_transforms)
    test_data  = datasets.ImageFolder(data_dir + '/test',  transform=eval_transforms)

    train_loader = torch.utils.data.DataLoader(train_data, batch_size=64, shuffle=True)
    valid_loader = torch.utils.data.DataLoader(valid_data, batch_size=32)
    test_loader  = torch.utils.data.DataLoader(test_data,  batch_size=32)

    image_datasets = [train_data, valid_data, test_data]
    data_loaders   = [train_loader, valid_loader, test_loader]

    # Load the pretrained backbone specified by --arch
    model = getattr(models, args.arch)(pretrained=True)

    # Freeze feature-extractor weights so only the classifier head is trained
    for param in model.parameters():
        param.requires_grad = False

    # Determine the input size of the original classifier
    # (works for VGG variants; for others, inspect model.classifier or model.fc)
    input_features = model.classifier[0].in_features
    hidden_units = args.hidden_units

    classifier = nn.Sequential(OrderedDict([
        ('fc1',      nn.Linear(input_features, hidden_units)),
        ('relu',     nn.ReLU()),
        ('dropout1', nn.Dropout(0.2)),
        ('fc2',      nn.Linear(hidden_units, 102)),
        ('output',   nn.LogSoftmax(dim=1))
    ]))

    model.classifier = classifier

    # Optimiser and loss -- Adam on classifier params only, NLLLoss pairs with LogSoftmax
    optimizer = optim.Adam(model.classifier.parameters(), lr=args.learning_rate)
    criterion = nn.NLLLoss()

    # Train and save
    epochs = args.epochs
    gpu = args.gpu
    train(model, criterion, optimizer, data_loaders, epochs, gpu)

    # Attach class-to-index mapping so we can recover labels at inference
    model.class_to_idx = image_datasets[0].class_to_idx
    saving_the_checkpoint(args.save_dir, model, optimizer, args, classifier)
    print(f"Checkpoint saved to {args.save_dir}")


if __name__ == "__main__":
    main()
