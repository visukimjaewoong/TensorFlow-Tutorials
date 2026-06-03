# 과적합 방지 기법 중 하나인 Dropout 을 사용해봅니다.
import sys
sys.path.append('..')

import tensorflow as tf
import numpy as np
from utils.data import load_mnist
from utils.training import create_session, train_mnist_epochs
from utils.evaluation import compute_accuracy, print_accuracy
from utils.visualization import plot_mnist_samples

mnist = load_mnist("./mnist/data/")

#########
# 신경망 모델 구성
######
X = tf.placeholder(tf.float32, [None, 784])
Y = tf.placeholder(tf.float32, [None, 10])
keep_prob = tf.placeholder(tf.float32)

W1 = tf.Variable(tf.random_normal([784, 256], stddev=0.01))
L1 = tf.nn.relu(tf.matmul(X, W1))
# 텐서플로우에 내장된 함수를 이용하여 dropout 을 적용합니다.
# 함수에 적용할 레이어와 확률만 넣어주면 됩니다. 겁나 매직!!
L1 = tf.nn.dropout(L1, keep_prob)

W2 = tf.Variable(tf.random_normal([256, 256], stddev=0.01))
L2 = tf.nn.relu(tf.matmul(L1, W2))
L2 = tf.nn.dropout(L2, keep_prob)

W3 = tf.Variable(tf.random_normal([256, 10], stddev=0.01))
model = tf.matmul(L2, W3)

cost = tf.reduce_mean(tf.nn.softmax_cross_entropy_with_logits(logits=model, labels=Y))
optimizer = tf.train.AdamOptimizer(0.001).minimize(cost)

#########
# 신경망 모델 학습
######
sess = create_session()

train_mnist_epochs(
    sess, optimizer, cost, mnist,
    num_epochs=30, batch_size=100,
    extra_feed=lambda bx, by: {X: bx, Y: by, keep_prob: 0.8}
)

#########
# 결과 확인
######
is_correct, accuracy = compute_accuracy(model, Y)
print_accuracy(sess, accuracy, feed_dict={X: mnist.test.images,
                                          Y: mnist.test.labels,
                                          keep_prob: 1})

#########
# 결과 확인 (matplot)
######
labels = sess.run(model,
                  feed_dict={X: mnist.test.images,
                             Y: mnist.test.labels,
                             keep_prob: 1})

plot_mnist_samples(mnist.test.images, labels)
