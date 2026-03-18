import pandas as pd
import jieba
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report

# 1. 加载数据
def load_data(file_path):
    df = pd.read_csv(file_path)
    # 核心步骤1：分词。中文必须先分词，引擎才能提取词频特征
    # 比如将 "去厨房" 切分为 "去 厨房"
    df['tokenized_text'] = df['text'].apply(lambda x: " ".join(jieba.cut(x)))
    return df['tokenized_text'], df['intent']

print("正在加载数据并进行 Jieba 分词...")
X_train, y_train = load_data('train_data.csv')
print(X_train)
X_test, y_test = load_data('test_data.csv')

# 2. 构建 NLP 流水线 (Pipeline)
# TfidfVectorizer: 将分词后的文本转化为 TF-IDF 数字向量 (特征提取)
# SVC: 支持向量机分类器 (线性核函数，速度最快，适合文本)
intent_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(ngram_range=(1, 2))), # 引入 bi-gram 捕捉局部词序
    ('svm', SVC(kernel='linear', probability=True))
])

# 3. 训练模型
print("\n开始训练 SVM 意图分类器...")
intent_pipeline.fit(X_train, y_train)
print("训练完成！")

# 4. 在测试集上进行预测与评测
print("\n--- 测试集评测报告 ---")
y_pred = intent_pipeline.predict(X_test)

# classification_report 会自动计算我们需要的各项评测指标
print("true label", y_test)
print("predict label", y_pred)
report = classification_report(y_test, y_pred)
print(report)

# 5. 实时测试接口
print("\n--- 实时推理测试 ---")
def predict_intent(text):
    # 推理时也必须经过相同的分词步骤

    tokenized = " ".join(jieba.cut(text))
    print(tokenized)
    intent = intent_pipeline.predict([tokenized])[0]
    # 获取分类的置信度概率
    probs = intent_pipeline.predict_proba([tokenized])[0]
    max_prob = max(probs)
    return intent, max_prob

test_sentences = ["赶紧停下", "帮我把那本书拿过来", "我们去阳台吧"]
for sentence in test_sentences:
    intent, prob = predict_intent(sentence)
    print(f"指令: '{sentence}' => 预测意图: [{intent}] (置信度: {prob:.2f})")