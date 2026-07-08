import numpy as np
from time import perf_counter as pc

# ========== 练习1：矩阵运算与性能优化 ==========
np.random.seed(42)
A, B = np.random.randn(1000, 2000), np.random.randn(2000, 3000)

# 1. 矩阵乘法计时
for op, f in [('dot', np.dot), ('@', lambda a,b:a@b), ('matmul', np.matmul)]:
    _=f(A,B)  # 预热
    t0=pc(); [f(A,B) for _ in range(3)]; t1=pc()
    print(f'{op:6s}: {(t1-t0)/3:.4f}s')

# 2. 内存布局：C vs F 行/列求和
M = np.ones((1000,1000))
for order in ('C','F'):
    arr = np.array(M, order=order)
    t0=pc(); arr.sum(axis=1); t1=pc()
    t2=pc(); arr.sum(axis=0); t3=pc()
    print(f'{order}布局 行求和:{(t1-t0):.4f}s 列求和:{(t3-t2):.4f}s')

# 3. 避免临时分配：A^2+2A+1 使用 out 参数
X = np.random.randn(500,500).astype(np.float32)
Y = np.empty_like(X); T = np.empty_like(X)
np.multiply(X, X, out=Y)
np.multiply(X, 2, out=T)
np.add(Y, T, out=Y)
np.add(Y, 1, out=Y)
print('out参数结果正确:', np.allclose(Y, X**2+2*X+1, atol=1e-6))

# ========== 练习2：金融数据分析 ==========
# 1. 对数收益率
p = np.array([100,102,105,103,107])
ret = np.diff(np.log(p))
print('对数收益率:', ret)

# 2. 移动平均 (cumsum方法更高效)
np.random.seed(123)
px = 100 + np.cumsum(np.random.randn(100)*0.5+0.1)
def ma(x,w):
    cs = np.cumsum(np.insert(x,0,0))
    return (cs[w:]-cs[:-w])/w
print('5日MA前5:', ma(px,5)[:5])

# 3. 风险分析 (1000股,252日)
R = np.random.randn(1000,252)*0.02+0.0005
vol = np.std(R, axis=1)*np.sqrt(252)
print(f'年化波动率均值:{vol.mean():.4f}')
corr = np.corrcoef(R)
print('平均相关系数:', np.mean(corr[np.triu_indices(1000,1)]))