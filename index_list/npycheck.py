# import numpy as np
#
#
#
# #
#
# # 创建1到10000的数字序列
# # arr = np.arange(1, 10001)
# #
# # # 将数组保存为 .npy 文件
# # np.save('numbers.npy', arr)
#
#
# import numpy as np
#
# # 加载 .npy 文件
# arr = np.load('numbers.npy')
#
# # 打印数组
# print(arr)
#


import numpy as np

# 创建一个256x256的ndarray
array = np.random.rand(4, 4)
print(array)
# 对每个元素取倒数
result = np.reciprocal(array)

# 输出结果
print(result)