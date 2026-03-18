import numpy as np
import pandas as pd
import jieba
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from gensim.models import KeyedVectors

# 1. 加载数据
def load_data(file_path):
    df = pd.read_csv(file_path)
    df['tokenized_text'] = df['text'].apply(lambda x: list(jieba.cut(x)))
    return df['tokenized_text'], df['intent']

print("正在加载数据并进行分词...")
X_train, y_train = load_data('train_data.csv')
X_test, y_test = load_data('test_data.csv')

# 2. 加载词向量 (替换为你下载的词向量文件)
VECTOR_FILE = 'cc.zh.300.vec' 
print(f"\n正在加载预训练词向量 ({VECTOR_FILE})...")
w2v_model = KeyedVectors.load_word2vec_format(VECTOR_FILE, binary=False, limit=300000)
print("加载成功！")

# 3. 徒手捏一个 SIF 转换器 (数学的暴力美学)
class SIFVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, w2v_model, a=1e-3):
        self.w2v = w2v_model
        self.a = a # SIF 的平滑参数
        self.word_weights = {}
        self.svd = TruncatedSVD(n_components=1, n_iter=7, random_state=42)

    def fit(self, X, y=None):
        # 魔法 1：计算 a / (a + p(w)) 平滑权重
        vocab_size = 0
        word_counts = {}
        for words in X:
            for w in words:
                word_counts[w] = word_counts.get(w, 0) + 1
                vocab_size += 1
                
        for word, count in word_counts.items():
            pw = count / vocab_size
            self.word_weights[word] = self.a / (self.a + pw)

        # 获取加权平均向量，用于拟合 SVD
        vectors = self._get_weighted_average(X)
        
        # 魔法 2：用 SVD 找出所有句子的“共同噪音方向”（第一主成分）
        self.svd.fit(vectors)
        return self

    def _get_weighted_average(self, X):
        vectors = []
        for words in X:
            vec = np.zeros(self.w2v.vector_size)
            valid_words = 0
            for word in words:
                if word in self.w2v:
                    # 如果遇到 OOV(生僻词)，赋予默认参数 a 作为权重
                    weight = self.word_weights.get(word, self.a)
                    vec += self.w2v[word] * weight
                    valid_words += 1
            if valid_words > 0:
                vec /= valid_words
            vectors.append(vec)
        return np.array(vectors)

    def transform(self, X):
        vectors = self._get_weighted_average(X)
        # 终极奥义：所有句子向量 减去 它们在噪音方向上的投影！
        # 公式：v = v - u * u^T * v
        pc = self.svd.components_[0]
        vectors = vectors - vectors.dot(pc.T).reshape(-1, 1) * pc
        return vectors

# 4. 构建 SIF + SVM 流水线
print("\n开始训练 SIF + SVM 意图分类器...")
sif_pipeline = Pipeline([
    ('sif', SIFVectorizer(w2v_model)),
    ('svm', SVC(kernel='linear', probability=True, C=1.0))
])

sif_pipeline.fit(X_train, y_train)
print("训练完成！")

# 5. 测试与推理
print("\n--- 测试集评测报告 ---")
y_pred = sif_pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

print("\n--- 实时推理测试 ---")
test_sentences = [
    "赶紧停下", 
    "待机", 
    "我们去阳台吧",
    "立刻停止所有的动作",
    "前往洗手间"
]
for sentence in test_sentences:
    tokenized = list(jieba.cut(sentence))
    intent = sif_pipeline.predict([tokenized])[0]
    probs = sif_pipeline.predict_proba([tokenized])[0]
    print(f"指令: '{sentence}' => 预测意图: [{intent}] (置信度: {max(probs):.2f})")