import numpy as np


def extract_regular_patches_3d(volume, patch_size=(50, 50, 50), stride=(50, 50, 50)):
    """Extract regular 3D patches from a single head CT volume."""
    d, h, w = volume.shape
    pd, ph, pw = patch_size
    sd, sh, sw = stride
    patches, coordinates = [], []
    for z in range(0, max(d - pd + 1, 1), sd):
        for y in range(0, max(h - ph + 1, 1), sh):
            for x in range(0, max(w - pw + 1, 1), sw):
                patch = volume[z:z + pd, y:y + ph, x:x + pw]
                padded = np.zeros(patch_size, dtype=volume.dtype)
                padded[: patch.shape[0], : patch.shape[1], : patch.shape[2]] = patch
                patches.append(padded)
                coordinates.append((z, y, x))
    return patches, coordinates
