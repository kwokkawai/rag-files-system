# GPT RAG 框架

这是一个基于OpenAI LLM的检索增强生成（RAG）程序框架，提供了完整的文档处理、向量存储、检索和生成功能。

## 功能特性

- 📄 **多格式文档支持**: PDF、TXT、MD、DOCX、HTML、CSV、JSON等格式
- 🔍 **智能检索**: 基于语义相似度的文档检索
- 🤖 **OpenAI集成**: 支持GPT-3.5-turbo和GPT-4模型
- 💬 **对话模式**: 支持多轮对话和上下文记忆
- 🌐 **Web界面**: 基于Flask的现代化Web界面
- ⚙️ **灵活配置**: 可配置的模型参数和系统设置
- 🧠 **多种嵌入模型**: 支持Sentence Transformers、OpenAI、自定义嵌入模型
- 🗄️ **向量数据库**: 支持ChromaDB、FAISS等向量数据库
- 📊 **批量处理**: 支持大量文档的批量处理和向量化

## 安装

### 方法1: 自动安装（推荐）

```bash
# 运行自动安装脚本
python install_dependencies.py
```

### 方法2: 手动安装

1. 克隆或下载项目
2. 安装依赖包：

```bash
# 安装基础依赖
pip install -r requirements.txt

# 如果遇到LangChain导入问题，尝试：
pip install langchain>=0.2.0 langchain-community>=0.2.0 langchain-openai>=0.1.0
```

### 方法3: 分步安装

```bash
# 1. 安装核心依赖
pip install openai>=1.0.0 python-dotenv>=1.0.0 flask>=2.3.0

# 2. 安装向量数据库
pip install chromadb>=0.4.0 sentence-transformers>=2.2.0

# 3. 安装LangChain
pip install langchain>=0.2.0 langchain-community>=0.2.0 langchain-openai>=0.1.0

# 4. 安装可选依赖（用于更多文档格式）
pip install python-docx>=0.8.11 beautifulsoup4>=4.11.0 lxml>=4.9.0
```

## 配置

1. 复制 `env_example.txt` 到 `.env`
2. 在 `.env` 文件中添加您的OpenAI API密钥：

```
OPENAI_API_KEY=your_openai_api_key_here
```

## 使用方法

### 1. 命令行模式

```bash
# 交互式模式
python main.py --interactive

# Web界面模式
python main.py --web

# 指定文档路径
python main.py --documents ./your_documents --interactive
```

### 2. 编程接口

```python
from src.rag_pipeline import RAGManager

# 创建RAG管理器
rag_manager = RAGManager()

# 快速设置
success = rag_manager.quick_setup(
    documents_path="./examples",
    openai_api_key="your_api_key"
)

# 查询
pipeline = rag_manager.get_pipeline()
result = pipeline.query("什么是人工智能？")
print(result['answer'])
```

### 3. 示例程序

```bash
# 基础使用示例
python example_usage.py

# 嵌入模型配置示例
python examples/embedding_models_example.py
```

### 4. 高级使用示例

```python
# 使用不同嵌入模型的完整示例
from src.rag_pipeline import RAGManager
from src.vector_store import VectorStore, CustomEmbedding

# 示例1: 使用OpenAI嵌入模型
rag_manager = RAGManager()
pipeline = rag_manager.create_pipeline(
    documents_path="./documents",
    openai_api_key="your_api_key"
)

# 示例2: 使用自定义嵌入模型
def my_embedding_function(text: str) -> List[float]:
    # 实现您的嵌入逻辑
    return [0.1, 0.2, 0.3]  # 示例向量

custom_model = CustomEmbedding(
    embed_function=my_embedding_function,
    dimension=3
)

vector_store = VectorStore(
    embedding_model=custom_model,
    vector_db_path="./custom_vector_db"
)

# 示例3: 批量处理多种文档格式
processor = DocumentProcessor()
documents = processor.process_documents("./mixed_documents")
# 自动处理PDF、Word、HTML、CSV等格式
```

## 项目结构

```
├── src/                      # 核心模块
│   ├── document_loader.py    # 文档加载和预处理
│   ├── vector_store.py       # 向量存储和嵌入
│   ├── retriever.py          # 文档检索
│   ├── llm_client.py         # OpenAI LLM集成
│   └── rag_pipeline.py       # RAG主流程
├── config/                   # 配置模块
│   └── settings.py           # 系统配置
├── examples/                 # 示例文档
│   ├── ai_introduction.md    # AI介绍文档
│   ├── machine_learning_basics.md  # 机器学习基础
│   └── deep_learning_intro.md      # 深度学习介绍
├── main.py                   # 主程序入口
├── web_app.py               # Web界面
├── example_usage.py         # 使用示例
├── requirements.txt         # 依赖包列表
└── README.md               # 项目说明
```

## 核心组件

### 1. 文档处理器 (DocumentProcessor)
- **支持格式**: PDF、TXT、MD、DOCX、HTML、CSV、JSON
- **智能分割**: 基于语义的文档块分割
- **元数据提取**: 自动提取文档信息和来源
- **批量处理**: 支持大量文档的并行处理

### 2. 向量存储 (VectorStore)
- **多种嵌入模型**:
  - Sentence Transformers模型（默认）
  - OpenAI嵌入模型
  - 自定义嵌入函数
- **向量数据库**: 基于ChromaDB，支持FAISS扩展
- **高效搜索**: 语义相似度搜索和混合检索
- **持久化存储**: 向量数据的持久化和管理

### 3. 检索器 (DocumentRetriever)
- **语义检索**: 基于向量相似度的文档检索
- **混合检索**: 结合语义和关键词的检索策略
- **上下文感知**: 支持多轮对话的上下文检索
- **阈值过滤**: 可配置的相似度阈值过滤

### 4. LLM客户端 (OpenAIClient)
- **模型支持**: GPT-3.5-turbo、GPT-4等
- **流式响应**: 支持实时流式输出
- **Token管理**: 自动Token计算和限制
- **错误处理**: 完善的错误处理和重试机制

### 5. RAG流程 (RAGPipeline)
- **端到端流程**: 完整的RAG处理流程
- **多模式支持**: 检索模式和对话模式
- **状态管理**: 系统状态和会话管理
- **可扩展性**: 支持自定义组件和策略

## 嵌入模型支持

### 1. Sentence Transformers模型（推荐）

```python
# 使用默认模型
vector_store = VectorStore(
    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
)

# 使用多语言模型
vector_store = VectorStore(
    embedding_model="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

# 使用中文优化模型
vector_store = VectorStore(
    embedding_model="sentence-transformers/distiluse-base-multilingual-cased"
)
```

**推荐模型**:
- `all-MiniLM-L6-v2`: 默认选择，平衡性能和速度
- `all-mpnet-base-v2`: 更高精度，适合英文文档
- `paraphrase-multilingual-MiniLM-L12-v2`: 多语言支持
- `distiluse-base-multilingual-cased`: 中文优化

### 2. OpenAI嵌入模型

```python
# 使用OpenAI嵌入模型
vector_store = VectorStore(
    embedding_model="openai",
    openai_api_key="your_api_key",
    openai_model="text-embedding-ada-002"
)
```

**OpenAI模型**:
- `text-embedding-ada-002`: 默认，性价比高（1536维）
- `text-embedding-3-small`: 更快更便宜（1536维）
- `text-embedding-3-large`: 更准确但更贵（3072维）

### 3. 自定义嵌入模型

```python
# 定义自定义嵌入函数
def custom_embed(text: str) -> List[float]:
    # 您的嵌入逻辑
    return embedding_vector

# 创建自定义嵌入模型
custom_model = CustomEmbedding(
    embed_function=custom_embed,
    dimension=384
)

# 使用自定义模型
vector_store = VectorStore(
    embedding_model=custom_model
)
```

## 文档格式支持

### 支持的文档格式

| 格式 | 扩展名 | 依赖包 | 说明 |
|------|--------|--------|------|
| PDF | .pdf | PyPDF2 | PDF文档 |
| 文本 | .txt | 内置 | 纯文本文件 |
| Markdown | .md | 内置 | Markdown文档 |
| Word | .docx | python-docx | Word文档 |
| HTML | .html | beautifulsoup4 | 网页文档 |
| CSV | .csv | 内置 | 结构化数据 |
| JSON | .json | 内置 | JSON数据 |

### 安装可选依赖

```bash
# 安装Word文档支持
pip install python-docx

# 安装HTML文档支持
pip install beautifulsoup4 lxml

# 安装所有可选依赖
pip install python-docx beautifulsoup4 lxml
```

## 配置选项

| 参数 | 默认值 | 说明 |
|------|--------|------|
| CHUNK_SIZE | 1000 | 文档块大小 |
| CHUNK_OVERLAP | 200 | 块重叠大小 |
| TOP_K_RESULTS | 5 | 检索结果数量 |
| TEMPERATURE | 0.7 | 生成温度 |
| MAX_TOKENS | 1000 | 最大Token数 |
| EMBEDDING_MODEL | sentence-transformers/all-MiniLM-L6-v2 | 嵌入模型 |
| VECTOR_DB_TYPE | chromadb | 向量数据库类型 |

## 使用场景

- 📚 **知识问答**: 基于文档库的智能问答
- 🔍 **文档检索**: 快速找到相关文档内容
- 💬 **智能客服**: 基于知识库的客服系统
- 📖 **学习助手**: 教育内容的智能问答
- 🏢 **企业知识管理**: 内部文档的智能检索

## 注意事项

1. 需要有效的OpenAI API密钥
2. 首次运行会下载嵌入模型，需要网络连接
3. 建议使用GPU加速嵌入计算（可选）
4. 大量文档处理可能需要较长时间

## 故障排除

### 常见问题

1. **ModuleNotFoundError: No module named 'langchain.text_splitter'**
   ```bash
   # 解决方案1: 更新LangChain版本
   pip install --upgrade langchain>=0.2.0 langchain-community>=0.2.0
   
   # 解决方案2: 使用自动安装脚本
   python install_dependencies.py
   ```

2. **API密钥错误**: 检查 `.env` 文件中的API密钥是否正确
3. **文档加载失败**: 确保文档路径正确且文件格式支持
4. **内存不足**: 减少 `CHUNK_SIZE` 或 `TOP_K_RESULTS` 参数
5. **网络连接问题**: 确保能访问OpenAI API和模型下载
6. **ChromaDB初始化失败**: 确保有足够的磁盘空间和权限

### LangChain版本兼容性

如果遇到LangChain导入问题，请尝试以下解决方案：

```bash
# 方案1: 安装最新版本
pip install --upgrade langchain langchain-community langchain-openai

# 方案2: 使用特定版本
pip install langchain==0.2.0 langchain-community==0.2.0

# 方案3: 清理并重新安装
pip uninstall langchain langchain-community langchain-openai
pip install langchain>=0.2.0 langchain-community>=0.2.0 langchain-openai>=0.1.0
```

### 日志调试

程序会输出详细的日志信息，可以通过日志定位问题：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

### 依赖检查

运行以下命令检查依赖是否正确安装：

```bash
python -c "
try:
    import langchain
    print('✅ LangChain:', langchain.__version__)
except ImportError as e:
    print('❌ LangChain导入失败:', e)

try:
    import openai
    print('✅ OpenAI:', openai.__version__)
except ImportError as e:
    print('❌ OpenAI导入失败:', e)

try:
    import chromadb
    print('✅ ChromaDB:', chromadb.__version__)
except ImportError as e:
    print('❌ ChromaDB导入失败:', e)
"
```

## 扩展功能

- 支持更多文档格式
- 集成其他向量数据库
- 添加更多LLM提供商
- 实现更复杂的检索策略
- 添加用户认证和权限管理

## 许可证

MIT License

## 贡献

欢迎提交Issue和Pull Request来改进这个项目！
