"""
RANSAC-Pi3: Geometry-Verified Token Selection for Scalable Visual Geometry Transformers

Core idea: Apply multi-view geometry consistency verification at the token level
to identify inlier tokens, enabling "fewer but better tokens" for improved
accuracy and longer sequence support.
"""

from .geometry_verifier import GeometryVerifier
from .ransac_pi3_model import RANSACPi3
