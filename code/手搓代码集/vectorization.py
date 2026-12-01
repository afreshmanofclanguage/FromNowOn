import numpy as np
import time
import torch

"""
a = np.random.rand(1000000)
b = np.random.rand(1000000)

tic = time.time()

c = np.dot(a,b)
toc = time.time()

print(f"vectorized:c = {c},used time = {1000 * (toc-tic)}")

c = 0

tic = time.time()
for i in range(1000000):
    c += a[i] * b[i]
toc = time.time()

print(f"non-vectorized:c = {c},used time = {1000 * (toc-tic)}")
"""


"""



# Logistic Regression -- vectorization
# forward and backward

for i in range(1,m+1):
    xi = X[:,i]
    yi = Y[:,i]
    zi = np.dot(w.T,xi) + b # biao
    ai = sigmoid(zi) # biao
    Li = L(ai,yi)  # 
    J += Li  # 

    dzi = ai-yi  # biao
    dw += (xi * dzi) # xiang * biao   n*1
--> 向量化以后，xi * dzi应当变为n*m






需要对着每个样本求平均值，所以就是按行求平均值，坍缩成一个n*1的列向量
    
    db += dzi # biao
--> 向量化以后，dz是1*m，需要对着每个样本求平均值，所以就是按行求平均值，坍缩成一个1*1的实数

J/=m
dw/=m  # 
db/=m  # 

w = w - alpha * dw
b = b - alpha * db
"""

def sigmoid(x):
    return 1

def CrossEntropyLoss(x,y):
    return 1

m = 1000
n = 1000
w = np.zeros(n)
dw = np.zeros(n) 
X = np.random.rand(n,m) # X是n*m
Y = np.random.rand(m,) # Y是列向量
b = 0
J = 0
db = 0
alpha = 0.0005

z = w @ X + b # (m,)
a = sigmoid(z) # a 是activation，是这个神经元的激活值（输出） (m,)
L = CrossEntropyLoss(a,Y) # ai和yi逐个计算，获得L: 1*m
J = np.mean(L) # 标量
dz = a - Y # (m,)
dw = X @ dz / m # n*m (m,) 
# X @ dz以后，矩阵坍缩成了一个（n,）的向量，形状符合dw。# 从单个样本来看，dw = xk * dz
# 所以对于m个样本，xk变为长度为m的向量X[k,:]，dz变为长度为m的向量，两者可以相乘坍缩到一个实数.X有n行，所以X @ dz / m就是每一个特征本轮即将获得的贡献dw。

db = np.mean(dz) # db是一个标量

w = w - alpha * dw
b = b - alpha * db


