import numpy as np
import pandas as pd
import jieba
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.base import BaseEstimator, TransformerMixin
from gensim.models import Word2Vec

# 1. 加载数据 (与之前相同)
def load_data(file_path):
    df = pd.read_csv(file_path)
    # 将文本切分为词汇列表，而不是字符串
    df['tokenized_text'] = df['text'].apply(lambda x: list(jieba.cut(x)))
    return df['tokenized_text'], df['intent']

print("正在加载数据并进行 Jieba 分词...")
X_train, y_train = load_data('train_data.csv')
X_test, y_test = load_data('test_data.csv')

# 2. 模拟“大厂预训练” (Pre-training)
# 在工业界，你会通过 gensim.models.KeyedVectors.load_word2vec_format 加载大厂的 bin 文件。
# 这里我们用一个微型语料库，让 Word2Vec 学习词汇的“语义分布”。
print("\n正在训练 Word2Vec 词向量模型...")
background_corpus = [
    # 告诉模型：厨房、客厅、阳台、卧室，都经常出现在“去”的后面
    ["去", "厨房"], ["去", "客厅"], ["去", "阳台"], ["去", "卧室"], ["移动", "到", "阳台"],
    # 告诉模型：立刻、赶紧、马上，都经常和“停止”搭配
    ["立刻", "停下来"], ["赶紧", "停下"], ["马上", "停止"], ["赶紧", "停止"],
    # 告诉模型：苹果、那本书、杯子，都是可以被“拿”的
    ["帮", "我", "把", "苹果", "拿过来"], ["帮", "我", "把", "那本书", "拿过来"],
    ["拿", "起", "杯子"], ["拿", "起", "扳手"]
]

# 将你的训练集数据和背景语料合并，一起喂给 Word2Vec
all_sentences = X_train.tolist() + background_corpus
# vector_size=50: 把每个词映射为50维的向量; window=2: 观察前后2个词
w2v_model = Word2Vec(sentences=all_sentences, vector_size=50, window=2, min_count=1, workers=4)

# 3. 编写自定义的 Word2Vec 转换器
# 因为 Scikit-learn 默认不支持 Word2Vec，我们需要写一个桥接类
class MeanEmbeddingVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, w2v_model):
        self.w2v_model = w2v_model
        self.vector_size = w2v_model.vector_size

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # 核心逻辑：句子的向量 = 句子中所有词的词向量的“平均值”
        # 比如 "去(1,0,0) 阳台(0,1,0)" -> 均值向量 (0.5, 0.5, 0)
        sentence_vectors = []
        for words in X:
            # 过滤掉模型没见过的词 (OOV)
            valid_words = [w for w in words if w in self.w2v_model.wv]
            if valid_words:
                # 提取词向量并求平均
                vec = np.mean([self.w2v_model.wv[w] for w in valid_words], axis=0)
            else:
                # 如果整句话全是生僻词，返回全0向量
                vec = np.zeros(self.vector_size)
            sentence_vectors.append(vec)
        return np.array(sentence_vectors)

# 4. 构建全新的 NLP 流水线 (Word2Vec + SVM)
print("\n开始训练 基于词向量的 SVM 分类器...")
intent_pipeline = Pipeline([
    ('w2v', MeanEmbeddingVectorizer(w2v_model)),
    ('svm', SVC(kernel='linear', probability=True))
])

intent_pipeline.fit(X_train, y_train)
print("训练完成！")

# 5. 测试集评测
print("\n--- 测试集评测报告 ---")
y_pred = intent_pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# 6. 实时推理测试 (见证奇迹的时刻)
print("\n--- 实时推理测试 ---")
def predict_intent(text):
    tokenized = list(jieba.cut(text))
    intent = intent_pipeline.predict([tokenized])[0]
    probs = intent_pipeline.predict_proba([tokenized])[0]
    max_prob = max(probs)
    return intent, max_prob

test_sentences = ["赶紧停下", "帮我把那本书拿过来", "我们去阳台吧"]
for sentence in test_sentences:
    intent, prob = predict_intent(sentence)
    print(f"指令: '{sentence}' => 预测意图: [{intent}] (置信度: {prob:.2f})")