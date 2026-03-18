import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import numpy as np

# 1. 加载数据
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df['text'].tolist(), df['intent'].tolist()

X_train, y_train = load_data('train_data.csv')
X_test, y_test = load_data('test_data.csv')

# 2. 加载原生的基础 BERT
MODEL_NAME = "bert-base-chinese"
print(f"正在加载原生 {MODEL_NAME}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# 注意：这里用的是基础 AutoModel，它不会帮你加任何分类头
model = AutoModel.from_pretrained(MODEL_NAME)

# 将模型设置为评估模式（关闭 Dropout 等训练专属特性）
model.eval()
# 如果有 GPU 则使用 GPU 加速特征提取
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# 3. 核心魔法：手写 [CLS] 向量提取器
def get_cls_embeddings(texts):
    embeddings = []
    # torch.no_grad() 彻底切断梯度计算，省内存且速度极快
    with torch.no_grad():
        for text in texts:
            # 文本转 Tensor
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
            # 前向传播
            outputs = model(**inputs)
            
            # outputs.last_hidden_state 的形状是: (batch_size, sequence_length, 768)
            # 我们只需要第 0 个位置的 token，也就是 [CLS] 的向量！
            cls_embedding = outputs.last_hidden_state[:, 0, :].cpu().squeeze().numpy()
            embeddings.append(cls_embedding)
            
    return np.array(embeddings)

def get_mean_pooling_embeddings(texts):
    embeddings = []
    with torch.no_grad():
        for text in texts:
            inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=32).to(device)
            outputs = model(**inputs)
            
            # 1. 拿到所有 Token 的 768 维输出: 形如 (1, seq_len, 768)
            hidden_states = outputs.last_hidden_state
            
            # 2. 拿到 Attention Mask (真实单词是 1，[PAD] 补齐的空格是 0)
            # 把它扩展成和 hidden_states 一样的维度 (1, seq_len, 768)
            attention_mask = inputs['attention_mask'].unsqueeze(-1).expand(hidden_states.size()).float()
            
            # 3. 将 [PAD] 的特征全部清零，然后把所有有效字的向量按维度相加
            sum_embeddings = torch.sum(hidden_states * attention_mask, 1)
            
            # 4. 计算这句话真实有多少个有效 Token，求平均
            sum_mask = torch.clamp(attention_mask.sum(1), min=1e-9)
            mean_pooled = (sum_embeddings / sum_mask).cpu().squeeze().numpy()
            
            embeddings.append(mean_pooled)
    return np.array(embeddings)

# 4. 提取特征矩阵
print("\n正在通过 BERT 提取 [CLS] 句向量，请稍候...")
X_train_vecs = get_mean_pooling_embeddings(X_train)
X_test_vecs = get_mean_pooling_embeddings(X_test)

# 5. 训练 SVM 分类器
print("正在训练古典王者 SVM 分类器...")
svm_clf = SVC(kernel='linear', probability=True, C=1.0)
svm_clf.fit(X_train_vecs, y_train)
print("训练瞬间完成！")

# 6. 测试集评测
print("\n--- 测试集评测报告 ---")
y_pred = svm_clf.predict(X_test_vecs)
print(classification_report(y_test, y_pred))

# 7. 实时推理测试
print("\n--- 实时推理测试 ---")
test_sentences = [
    "赶紧停下", 
    "待机",             
    "我们去阳台吧",
    "不要再动了",
    "把桌上的杯子递给我"
]

for sentence in test_sentences:
    vec = get_mean_pooling_embeddings([sentence])
    intent = svm_clf.predict(vec)[0]
    prob = max(svm_clf.predict_proba(vec)[0])
    print(f"指令: '{sentence}' => 预测意图: [{intent}] (置信度: {prob:.4f})")