import re
from collections import defaultdict, Counter

class SimpleBPETokenizer:
    def __init__(self, vocab_size=10):
        self.vocab_size = vocab_size
        self.merges = []  # 存储合并规则，例如：('e', 'r') -> 'er'
        self.vocab = {}   # 最终词表
        
    # 1. 文本预处理：将单词拆分为字符，并添加结束符
    def _preprocess(self, text):
        # 简单分词：按空格分割
        words = text.split()
        # 统计每个单词出现的频率
        word_freqs = Counter(words)
        
        # 将单词转换为字符元组，并添加 '</w>' 表示单词结束
        # 例如："hello" -> ('h', 'e', 'l', 'l', 'o', '</w>')
        split_words = {
            word: tuple(list(word) + ['</w>']) 
            for word in word_freqs
        }
        return split_words, word_freqs

    # 2. 统计相邻 Token 对的频率 (概率匹配的基础)
    def _get_pair_stats(self, split_words, word_freqs):
        pairs = defaultdict(int)
        for word, freq in word_freqs.items():
            symbols = split_words[word]
            # 遍历单词内的相邻字符对
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i+1])
                pairs[pair] += freq  # 累加频率 (频率越高，共现概率越大)
        return pairs

    # 3. 执行合并：将选中的对合并为新 Token
    def _merge(self, pair, split_words):
        new_token = pair[0] + pair[1]
        for word in split_words:
            symbols = split_words[word]
            print(symbols)
            # 查找并替换所有出现的 pair
            i = 0
            while i < len(symbols) - 1:
                if symbols[i] == pair[0] and symbols[i+1] == pair[1]:
                    # 合并：将 (a, b) 变为 (ab)
                    symbols = symbols[:i] + (new_token,) + symbols[i+2:]
                else:
                    i += 1
            split_words[word] = symbols
        return split_words

    # 训练主流程
    def train(self, text):
        print("--- 开始训练 ---")
        split_words, word_freqs = self._preprocess(text)
        
        # 初始词表大小为所有字符的数量
        current_vocab_size = len(set(char for word in split_words.values() for char in word))
        
        # 迭代合并，直到达到目标词表大小
        
        while current_vocab_size < self.vocab_size:
            print("current vocab size", current_vocab_size)
            print(self.vocab_size)
            pair_stats = self._get_pair_stats(split_words, word_freqs)
            
            if not pair_stats:
                break
                
            # 【概率匹配】找到出现频率最高的对
            best_pair = max(pair_stats, key=pair_stats.get)
            print(best_pair)
            freq = pair_stats[best_pair]
            
            print(f"Step {len(self.merges)+1}: 合并 {best_pair} (频率：{freq})")
            
            # 【组合逻辑】执行合并
            print(split_words)
            split_words = self._merge(best_pair, split_words)
            self.merges.append(best_pair)
            
            # 每合并一次，词表大小 +1 (两个符号变成了一个)
            current_vocab_size += 1
            
        # 构建最终词表
        self.vocab = set(char for word in split_words.values() for char in word)
        print(f"训练结束。最终词表大小：{len(self.vocab)}")
        return self.merges

    # 使用训练好的规则对新文本进行 Tokenize
    def encode(self, text):
        # 预处理
        tokens = list(text) + ['</w>'] # 简单处理，实际应按单词处理
        # 应用合并规则
        for pair in self.merges:
            new_token = pair[0] + pair[1]
            i = 0
            while i < len(tokens) - 1:
                if tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                    tokens[i] = new_token
                    tokens.pop(i+1)
                else:
                    i += 1
        return tokens

# ==========================================
# 测试运行
# ==========================================
corpus = "low low low high high"
tokenizer = SimpleBPETokenizer(vocab_size=8)
merges = tokenizer.train(corpus)

print("\n--- 合并规则 ---")
print(merges)

print("\n--- 编码测试 ---")
# 注意：这里简化了 encode，实际应按单词查表
# 这里仅演示逻辑，实际 'low' 会被编码为 ['l', 'ow', '</w>'] 等
encoded = tokenizer.encode("low")
print(f"'low' 的编码结果：{encoded}")