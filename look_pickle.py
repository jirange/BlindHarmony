import pickle
import matplotlib.pyplot as plt

# 加载协调后的结果
res_path = "/home/lengjingcheng/codes/BlindHarmony/data/ADNI/144-176/folder35177_train.pklv4"
with open(res_path, 'rb') as f:
    harmonized_slices = pickle.load(f)

# 显示第一张切片
plt.imshow(harmonized_slices[80], cmap='gray')
plt.title("BlindHarmony Harmonized Slice")
plt.axis('off')
plt.show()
