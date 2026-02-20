from pathlib import Path
import kornia_rs as K
import numpy as np

from conftest import DATA_DIR


def test_resize():
    # load an image with libjpeg-turbo
    img_path: Path = DATA_DIR / "dog.jpeg"
    img: np.ndarray = K.io.read_image_jpeg(str(img_path.absolute()), "rgb")

    # check the image properties
    assert img.shape == (195, 258, 3)

    img_resized: np.ndarray = K.imgproc.resize(img, (43, 34), "bilinear")
    assert img_resized.shape == (43, 34, 3)
