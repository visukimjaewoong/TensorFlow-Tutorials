import numpy as np
from tensorflow.examples.tutorials.mnist import input_data


def load_mnist(data_dir="./mnist/data/", one_hot=True):
    """MNIST 데이터를 로드합니다.

    지정한 폴더에 MNIST 데이터가 없는 경우 자동으로 데이터를 다운로드합니다.
    """
    return input_data.read_data_sets(data_dir, one_hot=one_hot)


def get_noise(batch_size, n_noise, noise_type='normal'):
    """GAN 학습에 사용할 랜덤 노이즈를 생성합니다.

    Args:
        batch_size: 배치 크기
        n_noise: 노이즈 벡터 크기
        noise_type: 'normal' (가우시안) 또는 'uniform' (-1~1 균등분포)
    """
    if noise_type == 'uniform':
        return np.random.uniform(-1., 1., size=[batch_size, n_noise])
    return np.random.normal(size=(batch_size, n_noise))
