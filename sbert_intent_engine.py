import pandas as pd
from sklearn.svm import SVC
from sklearn.metrics import classification_report
from sentence_transformers import SentenceTransformer

# 1. 加载你的 12 句话 (连 Jieba 分词都不需要了！)
def load_data(file_path):
    df = pd.read_csv(file_path)
    return df['text'].tolist(), df['intent'].tolist()

X_train, y_train = load_data('train_data.csv')
X_test, y_test = load_data('test_data.csv')

# 2. 召唤现代武器：轻量级 Sentence-BERT
# 这是一个专门为中文优化的句向量模型，只有 100多MB，下载一次后本地永久缓存
print("正在加载 Sentence-BERT 模型 (首次运行会自动下载)...")
sbert_model = SentenceTransformer('shibing624/text2vec-base-chinese')

# 3. 降维打击：直接把整句话变成 768 维的高质量上下文向量
print("正在抽取动态句向量...")
X_train_vecs = sbert_model.encode(X_train)
X_test_vecs = sbert_model.encode(X_test)

# 4. 训练分类器 (因为向量质量极高，简单的 SVM 就能闭眼乱杀)
svm_clf = SVC(kernel='linear', probability=True)
svm_clf.fit(X_train_vecs, y_train)

# 5. 评测与推理
print("\n--- 测试集评测报告 ---")
y_pred = svm_clf.predict(X_test_vecs)
print(classification_report(y_test, y_pred))

print("\n--- 实时推理测试 ---")
test_sentences = [
    "赶紧停下", 
    "待机",             # SIF 翻车的地方
    "我们去阳台吧",
    "不要再动了",
    "把桌上的杯子递给我" # 没见过的复杂句式
]

for sentence in test_sentences:
    # 推理极其简单，直接 encode
    vec = sbert_model.encode([sentence])
    intent = svm_clf.predict(vec)[0]
    prob = max(svm_clf.predict_proba(vec)[0])
    print(f"指令: '{sentence}' => 预测意图: [{intent}] (置信度: {prob:.2f})")