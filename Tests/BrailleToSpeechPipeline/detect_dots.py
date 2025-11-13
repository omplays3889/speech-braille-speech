import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F
import cv2

def dot_grid(filePath: str):
    img = cv2.imread(filePath)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (28, 28))  # or your image size

    # Optionally binarize
    # _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Use 'gray' for mean calculation

    grid_size = 2
    h, w = gray.shape
    threshold = 50  # Adjust this value as needed

    dot_map = np.zeros((h // grid_size, w // grid_size), dtype=np.uint8)

    for y in range(0, h - grid_size + 1, grid_size):
        for x in range(0, w - grid_size + 1, grid_size):
            region = gray[y:y+grid_size, x:x+grid_size]
            mean_val = np.mean(region)
            # If region is dark, mark as dot
            if mean_val < threshold:
                dot_map[y // grid_size, x // grid_size] = 1  # 1 for black/dot
            # Optionally, print or store mean values
            # print(f"Grid ({x},{y}) mean: {mean_val}")

    # Visualize the dot map
    print(dot_map)
    return dot_map

def _detect_dots_in_cell(image_path):
    dot_map = dot_grid(image_path)
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (28, 28))  # Ensure 28x28

    # Increase contrast
    gray = cv2.equalizeHist(gray)

    # Threshold (Otsu)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    w, h = 28, 28
    dot_coords = [
        [(3, 2), (3,3), (4,2), (4,3)],  # Dot 1 (7, 4)
        [(3, 6), (3,7), (4,6), (4,7)],   # Dot 2 (7, 14)
        [(3, 10), (3,11), (4,10), (4,11)],  # Dot 3 (7, 23)
        [(9, 2), (9,3), (10,2), (10,3)],  # Dot 4 (21, 4)
        [(9, 6), (9,7), (10,6), (10,7)],   # Dot 5 (21, 14)
        [(9, 10), (9,11), (10,10), (10,11)]  # Dot 6 (21, 23)
    ]

    dots = []

    for i, dot_points in enumerate(dot_coords):
        count_on = sum(dot_map[y, x] == 1 for (x, y) in dot_points)
        if count_on >= 1:
            dots.append(i+1)

    print("Detected dots:", dots)
    return dots      