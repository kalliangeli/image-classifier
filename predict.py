"""
predict.py -- Use a trained checkpoint to classify a flower image.

Loads a saved model, preprocesses the input image with the same
normalisation used during training, and reports the top-K most
probable classes with their human-readable names.

Usage example:
    python predict.py checkpoint.pth --filepath flowers/test/1/image_06743.jpg --topk 5 --gpu gpu
"""

import argparse
import torch
from torchvision import transforms
import torch.nn.functional as F
import numpy as np
from PIL import Image
from utils import loading_the_checkpoint, load_cat_names


# ── Argument parsing ────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Predict the flower class for a given image."
    )
    parser.add_argument('checkpoint', action='store', default='checkpoint.pth')
    parser.add_argument('--topk', dest='topk', type=int, default=5)
    parser.add_argument('--filepath', dest='filepath',
                        default='flowers/test/100/image_07926.jpg')
    parser.add_argument('--category_names', dest='category_names',
                        default='cat_to_name.json')
    parser.add_argument('--gpu', action='store', default='gpu',
                        help="'gpu' to use CUDA, anything else for CPU")
    return parser.parse_args()


# ── Image preprocessing ─────────────────────────────────────────────

def process_image(image_path):
    """Apply the same resize, crop, and normalisation used during evaluation.

    Reads a PIL image from disk and returns a float tensor ready for the model.
    """
    img_pil = Image.open(image_path)

    img_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return img_transforms(img_pil)


# ── Prediction ──────────────────────────────────────────────────────

def predict(image_path, model, topk=5, gpu='gpu'):
    """Return the top-K probabilities and corresponding class indices.

    The model is set to eval mode and inference is run under torch.no_grad
    to save memory.
    """
    device = torch.device('cuda' if gpu == 'gpu' and torch.cuda.is_available()
                          else 'cpu')
    model.to(device)
    model.eval()

    # Preprocess and add batch dimension
    img_tensor = process_image(image_path).unsqueeze(0).float().to(device)

    with torch.no_grad():
        output = model.forward(img_tensor)

    # Convert log-probabilities to probabilities and pick top-K
    probabilities = F.softmax(output, dim=1)
    top_probs, top_indices = probabilities.topk(topk)

    # Move to CPU / numpy for downstream use
    top_probs = top_probs.cpu().numpy()[0]
    top_indices = top_indices.cpu().numpy()[0]

    # Map model indices back to the original dataset class labels
    index_to_class = {val: key for key, val in model.class_to_idx.items()}
    top_classes = [int(index_to_class[idx]) for idx in top_indices]

    return top_probs, top_classes


# ── Main entry point ────────────────────────────────────────────────

def main():
    args = parse_args()

    model = loading_the_checkpoint(args.checkpoint)
    cat_to_name = load_cat_names(args.category_names)

    probs, classes = predict(args.filepath, model, args.topk, args.gpu)
    labels = [cat_to_name[str(c)] for c in classes]

    print(f"\nImage: {args.filepath}")
    print(f"{'Rank':<6} {'Class':<30} {'Probability':>12}")
    print("-" * 50)
    for rank, (label, prob) in enumerate(zip(labels, probs), start=1):
        print(f"{rank:<6} {label:<30} {prob:>12.4f}")


if __name__ == "__main__":
    main()
