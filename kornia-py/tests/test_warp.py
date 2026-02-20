from pathlib import Path
import numpy as np
import kornia_rs as K

from conftest import DATA_DIR


def test_warp_affine():
    # load an image with libjpeg-turbo
    img_path: Path = DATA_DIR / "dog.jpeg"
    img: np.ndarray = K.io.read_image_jpeg(str(img_path.absolute()), "rgb")

    # check the image properties
    assert img.shape == (195, 258, 3)

    affine_matrix = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)

    img_transformed: np.ndarray = K.imgproc.warp_affine(
        img, affine_matrix, img.shape[:2], "bilinear"
    )
    assert (img_transformed == img).all()


def test_warp_perspective():
    img_path: Path = DATA_DIR / "dog.jpeg"
    img: np.ndarray = K.io.read_image_jpeg(str(img_path.absolute()), "rgb")

    assert img.shape == (195, 258, 3)

    perspective_matrix = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)

    img_transformed: np.ndarray = K.imgproc.warp_perspective(
        img, perspective_matrix, img.shape[:2], "bilinear"
    )
    assert (img_transformed == img).all()
