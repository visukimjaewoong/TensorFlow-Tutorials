import tensorflow as tf


def compute_accuracy(model, Y):
    """모델 예측값과 실제 레이블의 정확도를 계산하는 텐서를 생성합니다.

    Args:
        model: 모델 출력 텐서
        Y: 실제 레이블 텐서 (one-hot 형식)

    Returns:
        (is_correct, accuracy) 텐서 튜플
    """
    is_correct = tf.equal(tf.argmax(model, 1), tf.argmax(Y, 1))
    accuracy = tf.reduce_mean(tf.cast(is_correct, tf.float32))
    return is_correct, accuracy


def print_accuracy(sess, accuracy, feed_dict):
    """정확도를 계산하고 출력합니다."""
    print('정확도:', sess.run(accuracy, feed_dict=feed_dict))


def evaluate_classification(sess, model, X, Y, x_data, y_data):
    """분류 결과를 평가하고 예측값, 실제값, 정확도를 출력합니다.

    04/05장의 분류 문제에서 사용되는 평가 패턴입니다.

    Args:
        sess: TensorFlow 세션
        model: 모델 출력 텐서
        X: 입력 플레이스홀더
        Y: 레이블 플레이스홀더
        x_data: 입력 데이터
        y_data: 레이블 데이터
    """
    prediction = tf.argmax(model, 1)
    target = tf.argmax(Y, 1)
    print('예측값:', sess.run(prediction, feed_dict={X: x_data}))
    print('실제값:', sess.run(target, feed_dict={Y: y_data}))

    is_correct = tf.equal(prediction, target)
    accuracy = tf.reduce_mean(tf.cast(is_correct, tf.float32))
    print('정확도: %.2f' % sess.run(accuracy * 100, feed_dict={X: x_data, Y: y_data}))
