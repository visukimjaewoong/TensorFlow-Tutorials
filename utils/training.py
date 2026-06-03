import tensorflow as tf


def create_session():
    """TensorFlow 세션을 생성하고 전역 변수를 초기화합니다."""
    sess = tf.Session()
    sess.run(tf.global_variables_initializer())
    return sess


def restore_or_init_session(sess, saver, model_dir='./model'):
    """체크포인트가 있으면 복원하고, 없으면 전역 변수를 초기화합니다.

    Args:
        sess: TensorFlow 세션
        saver: tf.train.Saver 인스턴스
        model_dir: 체크포인트 디렉토리 경로
    """
    ckpt = tf.train.get_checkpoint_state(model_dir)
    if ckpt and tf.train.checkpoint_exists(ckpt.model_checkpoint_path):
        saver.restore(sess, ckpt.model_checkpoint_path)
    else:
        sess.run(tf.global_variables_initializer())


def train_mnist_epochs(sess, optimizer, cost, mnist, num_epochs,
                       batch_size=100, extra_feed=None, cost_format='{:.3f}'):
    """MNIST 데이터에 대해 미니배치 학습을 수행합니다.

    Args:
        sess: TensorFlow 세션
        optimizer: 최적화 연산
        cost: 비용 함수 텐서
        mnist: MNIST 데이터셋
        num_epochs: 학습 에포크 수
        batch_size: 배치 크기
        extra_feed: 매 배치마다 feed_dict에 추가할 dict (예: {keep_prob: 0.8})
        cost_format: 비용 출력 포맷 문자열
    """
    total_batch = int(mnist.train.num_examples / batch_size)

    for epoch in range(num_epochs):
        total_cost = 0

        for i in range(total_batch):
            batch_xs, batch_ys = mnist.train.next_batch(batch_size)

            feed_dict = {
                'X': batch_xs,
                'Y': batch_ys,
            }

            if extra_feed is not None:
                feed_dict = extra_feed(batch_xs, batch_ys)

            _, cost_val = sess.run([optimizer, cost], feed_dict=feed_dict)
            total_cost += cost_val

        print('Epoch:', '%04d' % (epoch + 1),
              'Avg. cost =', cost_format.format(total_cost / total_batch))

    print('최적화 완료!')
