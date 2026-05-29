"""
utils.py -- Shared utility functions for the Image Classifier project.

Handles checkpoint saving/loading and category-name mapping.
Used by both train.py and predict.py.
"""

import torch
from torchvision import models
from collections import OrderedDict
from torch import nn
import json


def saving_the_checkpoint(path, model, optimizer, args, classifier):
    """Persist model state, classifier architecture, and training metadata.

    Saves only the state_dict (not the full model object) so the checkpoint
    stays portable across different PyTorch versions.
    """
    checkpoint = {
        'arch': args.arch,
        'learning_rate': args.learning_rate,
        'hidden_units': args.hidden_units,
        'classifier': classifier,
        'epochs': args.epochs,
        'optimizer_state_dict': optimizer.state_dict(),
        'state_dict': model.state_dict(),
        'class_to_idx': model.class_to_idx
    }
    torch.save(checkpoint, path)


def loading_the_checkpoint(filepath):
    """Rebuild the full model from a saved checkpoint.

    Reconstructs the pretrained backbone from the stored architecture name,
    attaches the custom classifier, and loads the learned weights.
    """
    checkpoint = torch.load(filepath, map_location='cpu')

    # Rebuild the pretrained backbone based on the saved architecture
    arch = checkpoint.get('arch', 'vgg16')
    model = getattr(models, arch)(pretrained=True)

    # Freeze feature parameters (same as during training)
    for param in model.parameters():
        param.requires_grad = False

    # Attach the saved classifier head and load trained weights
    model.classifier = checkpoint['classifier']
    model.load_state_dict(checkpoint['state_dict'])
    model.class_to_idx = checkpoint['class_to_idx']

    return model


def load_cat_names(filename):
    """Load the JSON mapping from class indices to human-readable flower names."""
    with open(filename) as f:
        category_names = json.load(f)
    return category_names
