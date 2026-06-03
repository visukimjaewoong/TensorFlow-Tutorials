import numpy as np
import matplotlib.pyplot as plt


def plot_mnist_samples(images, labels, num_samples=10):
    """MNIST 예측 결과를 matplotlib 으로 시각화합니다.

    Args:
        images: MNIST 이미지 배열
        labels: 모델 예측 레이블 배열
        num_samples: 표시할 샘플 수
    """
    fig = plt.figure()
    for i in range(num_samples):
        subplot = fig.add_subplot(2, 5, i + 1)
        subplot.set_xticks([])
        subplot.set_yticks([])
        subplot.set_title('%d' % np.argmax(labels[i]))
        subplot.imshow(images[i].reshape((28, 28)),
                       cmap=plt.cm.gray_r)
    plt.show()


def save_sample_images(samples, sample_size, save_path):
    """생성된 이미지 샘플을 1행으로 저장합니다.

    GAN 에서 생성된 이미지를 저장하는 데 사용됩니다.

    Args:
        samples: 생성된 이미지 배열
        sample_size: 샘플 수
        save_path: 저장 경로 (예: 'samples/000.png')
    """
    fig, ax = plt.subplots(1, sample_size, figsize=(sample_size, 1))
    for i in range(sample_size):
        ax[i].set_axis_off()
        ax[i].imshow(np.reshape(samples[i], (28, 28)))
    plt.savefig(save_path, bbox_inches='tight')
    plt.close(fig)


def save_sample_images_2row(original_images, generated_samples, sample_size, save_path):
    """원본 이미지와 생성된 이미지를 2행으로 비교하여 저장합니다.

    Autoencoder/GAN2 에서 원본과 생성 이미지를 비교하는 데 사용됩니다.

    Args:
        original_images: 원본 이미지 배열
        generated_samples: 생성된 이미지 배열
        sample_size: 샘플 수
        save_path: 저장 경로 또는 None (plt.show() 사용)
    """
    fig, ax = plt.subplots(2, sample_size, figsize=(sample_size, 2))
    for i in range(sample_size):
        ax[0][i].set_axis_off()
        ax[1][i].set_axis_off()
        ax[0][i].imshow(np.reshape(original_images[i], (28, 28)))
        ax[1][i].imshow(np.reshape(generated_samples[i], (28, 28)))

    if save_path:
        plt.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()
