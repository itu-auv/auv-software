"""Reference-based segmentation with DINOv3 dense features.

features.py   image -> grid of patch feature vectors
reference.py  painted masks -> saved reference (.npz)
matcher.py    reference + new image -> segmentation mask and boxes
"""
