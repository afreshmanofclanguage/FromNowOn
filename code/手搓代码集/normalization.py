import numpy as np

X = np.array([1,2,3,4,5])
# mu = 3 sigma = 1.414
X = (X - X.mean())/ X.std()
print(X)
# std 标准差sigma   var 方差 = sigma ** 2