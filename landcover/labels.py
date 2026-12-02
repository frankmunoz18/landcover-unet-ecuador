"""Legends: conversion between RGB mask colours and integer class ids.

The photo-interpreted land-cover layers were rasterised keeping their ArcGIS
symbology, so in every training mask each class is one RGB colour. A legend
CSV in ``legends/`` lists ``class_id, name, r, g, b`` for each class. These
CSVs replace the ``rgb_to_2D_label`` / ``label_to_rgb`` functions that were
copied, with a different class list, into every experiment.
"""

import csv

import numpy as np


def load_legend(csv_path):
    """Read a legend CSV and return a list of ``(class_id, name, rgb)`` in file order."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return [
            (int(row["class_id"]), row["name"], np.array([int(row["r"]), int(row["g"]), int(row["b"])]))
            for row in csv.DictReader(f)
        ]


def rgb_to_2D_label(label, legend):
    """Replace the RGB colour of every pixel with its integer class id.

    Args:
        label: ``(H, W, 3)`` RGB mask.
        legend: output of :func:`load_legend`.

    Returns:
        ``(H, W)`` uint8 array of class ids. Colours not in the legend become 0
        (unlabeled). Classes are assigned in legend order, so if two classes
        share a colour the later one wins.
    """
    label_seg = np.zeros(label.shape[:2], dtype=np.uint8)
    for class_id, _name, rgb in legend:
        label_seg[np.all(label == rgb, axis=-1)] = class_id
    return label_seg


def masks_to_labels(mask_dataset, legend):
    """Convert a stack of RGB mask patches ``(N, H, W, 3)`` into class ids ``(N, H, W, 1)``."""
    labels = np.array([rgb_to_2D_label(mask, legend) for mask in mask_dataset])
    labels = np.expand_dims(labels, axis=3)
    print("Unique labels in label dataset are: ", np.unique(labels))
    return labels


def label_to_rgb(predicted_image, legend):
    """Colourise an ``(H, W)`` array of class ids with the legend colours -> ``(H, W, 3)`` uint8."""
    segmented_img = np.zeros((predicted_image.shape[0], predicted_image.shape[1], 3))
    for class_id, _name, rgb in legend:
        segmented_img[predicted_image == class_id] = rgb
    return segmented_img.astype(np.uint8)
