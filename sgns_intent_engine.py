import numpy as np
import pandas as pd
import jieba
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from gensim.models import KeyedVectors

# 1. 加载数据 (保持不变)
def load_data(file_path):
    df = pd.read_csv(file_path)
    # 依然需要 Jieba 分词，因为预训练词典是基于词的
    df['tokenized_text'] = df['text'].apply(lambda x: list(jieba.cut(x)))
    return df['tokenized_text'], df['intent']

print("正在加载训练集与测试集...")
X_train, y_train = load_data('train_data.csv')
X_test, y_test = load_data('test_data.csv')

# 2. 加载开源预训练词向量
# 注意：这里替换为你实际下载解压后的文件路径
VECTOR_FILE = 'cc.zh.300.vec' #'sgns.sogou.word' 
print(f"\n正在加载开源预训练词向量 ({VECTOR_FILE})... 这可能需要十几秒钟到一分钟，请耐心等待...")
# limit=300000 表示只加载最高频的前 30 万个词，防止内存爆掉，对控制指令足够了
w2v_model = KeyedVectors.load_word2vec_format(VECTOR_FILE, binary=False, limit=300000)
print("预训练词向量加载成功！")

# 3. 编写核心武器：TF-IDF 加权词向量转换器
class TfidfWeightedW2V(BaseEstimator, TransformerMixin):
    def __init__(self, w2v_model):
        self.w2v_model = w2v_model
        self.vector_size = w2v_model.vector_size
        self.tfidf_model = TfidfVectorizer()
        self.word2weight = None

    def fit(self, X, y=None):
        # 训练 TF-IDF 模型，学习哪些词是重要的
        # 需要把词列表重新拼接成字符串供 TfidfVectorizer 消费
        X_strings = [" ".join(words) for words in X]
        self.tfidf_model.fit(X_strings)
        
        # 构建一个 词 -> IDF权重 的字典，方便后续快速查找
        # 取 max_idf 是为了给没见过的生僻词一个兜底的高权重（认为生僻词往往包含关键信息）
        max_idf = max(self.tfidf_model.idf_)
        self.word2weight = {
            word: self.tfidf_model.idf_[i] 
            for word, i in self.tfidf_model.vocabulary_.items()
        }
        self.max_idf = max_idf
        return self

    def transform(self, X):
        sentence_vectors = []
        for words in X:
            vec = np.zeros(self.vector_size)
            weight_sum = 0.0
            for word in words:
                # 只有当预训练大词典里有这个词时，才进行计算
                if word in self.w2v_model:
                    # 如果训练集中没有这个词，赋予最大 TF-IDF 权重
                    weight = self.word2weight.get(word, self.max_idf)
                    # 向量 = 向量 + (该词的向量 * 该词的权重)
                    vec += self.w2v_model[word] * weight
                    weight_sum += weight
            
            # 求加权平均
            if weight_sum != 0:
                vec /= weight_sum
            sentence_vectors.append(vec)
        return np.array(sentence_vectors)

# 4. 构建终极 NLP 流水线
print("\n开始训练 TF-IDF加权 Word2Vec + SVM 分类器...")
pro_pipeline = Pipeline([
    ('tfidf_w2v', TfidfWeightedW2V(w2v_model)),
    ('svm', SVC(kernel='linear', probability=True, C=1.0))
])

pro_pipeline.fit(X_train, y_train)
print("训练完成！")

# 5. 测试集评测
print("\n--- 测试集评测报告 ---")
y_pred = pro_pipeline.predict(X_test)
print(classification_report(y_test, y_pred))

# 6. 见证奇迹的实时推理测试
print("\n--- 实时推理测试 ---")
def predict_intent(text):
    tokenized = list(jieba.cut(text))
    intent = pro_pipeline.predict([tokenized])[0]
    probs = pro_pipeline.predict_proba([tokenized])[0]
    max_prob = max(probs)
    return intent, max_prob

test_sentences = [
    "赶紧停下", 
    "帮我把那本书拿过来", 
    "我们去阳台吧",
    "立刻停止所有的动作", # 极限泛化测试
    "前往洗手间"         # 极限泛化测试
]
for sentence in test_sentences:
    intent, prob = predict_intent(sentence)
    print(f"指令: '{sentence}' => 预测意图: [{intent}] (置信度: {prob:.2f})")