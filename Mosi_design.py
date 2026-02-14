import pickle

# 读取.pkl文件
with open('/data/temporary/2024/lzy/Hhua/autodl-tmp/mosi/unaligned_50.pkl', 'rb') as f:
    data = pickle.load(f)

# 打印数据集的顶层键 数据集的顶层键: dict_keys(['train', 'valid', 'test'])
print("数据集的顶层键:", data.keys())

# 检查每个键下的子键 dict_keys(['raw_text', 'audio', 'vision', 'id', 'text', 'text_bert', 'audio_lengths', 'vision_lengths', 'annotations', 'classification_labels', 'regression_labels'])
for split in data:
    print(f"\n'{split}' 部分包含的键:")
    print(data[split].keys())
# print(data[train][raw_text])

# 提取 'raw_text' 和 'id' 字段
# train_raw_vision = data['train']['vision']
train_raw_text = data['train']['regression_labels']
test_raw_text = data['test']['regression_labels']
valid_raw_text = data['valid']['regression_labels']


with open('train_classification_labels.txt', 'w', encoding='utf-8') as f:
    for text in train_raw_text:
        text = str(text)
        f.write(text + '\n')

# 保存验证集的原始文本到文件
with open('valid_classification_labels.txt', 'w', encoding='utf-8') as f:
    for text in valid_raw_text:
        text = str(text)
        f.write(text + '\n')

# 保存测试集的原始文本到文件
with open('test_classification_labelstxt', 'w', encoding='utf-8') as f:
    for text in test_raw_text:
        text = str(text)
        f.write(text + '\n')