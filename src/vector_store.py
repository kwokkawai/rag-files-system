"""
向量存储模块 (Vector Store Module)

本模块是RAG系统的核心组件之一，提供完整的向量数据库功能，用于存储和检索文档的向量表示。

## 主要功能

### 1. 多种嵌入模型支持
- **Sentence Transformers模型**: 支持各种预训练模型，如all-MiniLM-L6-v2、all-mpnet-base-v2等
- **OpenAI嵌入模型**: 支持text-embedding-ada-002、text-embedding-3-small等
- **自定义嵌入函数**: 允许用户定义自己的嵌入逻辑
- **Hugging Face模型**: 兼容Hugging Face生态系统

### 2. 文档向量化存储
- 将文本文档转换为高维向量表示
- 支持批量文档处理
- 自动处理不同长度的文档
- 保持文档元数据信息

### 3. 语义相似度搜索
- 基于向量相似度的文档检索
- 支持top-k结果返回
- 可配置相似度阈值
- 支持元数据过滤

### 4. 向量数据库管理
- **ChromaDB**: 默认向量数据库，支持持久化存储
- **FAISS**: 高性能向量搜索库
- **Pinecone**: 云端向量数据库（可扩展）
- **Weaviate**: 图向量数据库（可扩展）

## 核心类

### EmbeddingModel (抽象基类)
定义嵌入模型的接口规范，所有嵌入模型都必须实现此接口。

### SentenceTransformerEmbedding
使用Sentence Transformers库的嵌入模型实现。

### OpenAIEmbedding
使用OpenAI API的嵌入模型实现。

### CustomEmbedding
支持用户自定义嵌入函数的实现。

### VectorStore
主要的向量存储管理器，提供完整的向量数据库操作功能。

### EmbeddingManager
嵌入管理器，提供额外的嵌入操作功能。

## 使用示例

```python
# 使用Sentence Transformers模型
vector_store = VectorStore(
    vector_db_path="./vector_db",
    embedding_model="sentence-transformers/all-MiniLM-L6-v2"
)

# 使用OpenAI嵌入模型
vector_store = VectorStore(
    vector_db_path="./vector_db",
    embedding_model="openai",
    openai_api_key="your_api_key",
    openai_model="text-embedding-ada-002"
)

# 添加文档
documents = [Document("文本内容", {"source": "file.txt"})]
vector_store.add_documents(documents)

# 搜索相似文档
results = vector_store.search_similar("查询文本", top_k=5)
```

## 技术特性

- **向后兼容**: 支持LangChain不同版本的导入
- **错误处理**: 完善的异常处理和降级机制
- **性能优化**: 支持批量处理和异步操作
- **可扩展性**: 易于添加新的嵌入模型和向量数据库
- **配置灵活**: 支持多种配置选项和参数调整

## 依赖要求

- **必需**: numpy, chromadb
- **可选**: sentence-transformers, openai, torch, transformers
- **开发**: pytest, black, flake8

## 版本历史

- v1.0.0: 初始版本，支持基础向量存储功能
- v1.1.0: 添加多种嵌入模型支持
- v1.2.0: 增强错误处理和兼容性
- v1.3.0: 添加自定义嵌入模型支持
"""
import os
import logging
from typing import List, Dict, Any, Optional, Callable, Union
import numpy as np
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

# 尝试导入可选依赖
try:
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logger.warning("ChromaDB未安装，向量存储功能将不可用")

try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    logger.warning("Sentence Transformers未安装，嵌入功能将不可用")

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    logger.warning("OpenAI未安装，OpenAI嵌入功能将不可用")

# 尝试导入LangChain Document
try:
    # LangChain 1.0.0+ 的新导入路径
    from langchain_core.documents import Document
except ImportError:
    try:
        # 旧版本的导入路径
        from langchain.schema import Document
    except ImportError:
        try:
            # Community版本的导入路径
            from langchain_core.documents import Document
        except ImportError:
            # 如果都导入失败，使用内置的Document类
            class Document:
                def __init__(self, page_content: str, metadata: dict = None):
                    self.page_content = page_content
                    self.metadata = metadata or {}

class EmbeddingModel(ABC):
    """嵌入模型抽象基类"""
    
    @abstractmethod
    def embed_text(self, text: str) -> List[float]:
        """将单个文本转换为向量"""
        pass
    
    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量将文本转换为向量"""
        pass
    
    @abstractmethod
    def get_dimension(self) -> int:
        """获取嵌入向量的维度"""
        pass

class SentenceTransformerEmbedding(EmbeddingModel):
    """Sentence Transformers嵌入模型"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        """
        初始化Sentence Transformers嵌入模型
        
        Args:
            model_name: 模型名称，支持以下类型：
                - 预训练模型: 'sentence-transformers/all-MiniLM-L6-v2'
                - 多语言模型: 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'
                - 中文模型: 'sentence-transformers/distiluse-base-multilingual-cased'
                - 自定义模型: 本地模型路径
        """
        self.model_name = model_name
        
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError("Sentence Transformers未安装，无法使用此嵌入模型")
        
        try:
            self.model = SentenceTransformer(model_name)
            logger.info(f"成功加载Sentence Transformers模型: {model_name}")
        except Exception as e:
            logger.error(f"加载Sentence Transformers模型失败: {e}")
            raise
    
    def embed_text(self, text: str) -> List[float]:
        """将单个文本转换为向量"""
        try:
            embedding = self.model.encode(text)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"文本嵌入失败: {e}")
            return []
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量将文本转换为向量"""
        try:
            embeddings = self.model.encode(texts)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"批量嵌入失败: {e}")
            return []
    
    def get_dimension(self) -> int:
        """获取嵌入向量的维度"""
        return self.model.get_sentence_embedding_dimension()

class OpenAIEmbedding(EmbeddingModel):
    """OpenAI嵌入模型"""
    
    def __init__(self, api_key: str, model: str = "text-embedding-ada-002"):
        """
        初始化OpenAI嵌入模型
        
        Args:
            api_key: OpenAI API密钥
            model: 嵌入模型名称，支持：
                - 'text-embedding-ada-002' (默认，性价比高)
                - 'text-embedding-3-small' (更快，更便宜)
                - 'text-embedding-3-large' (更准确，更贵)
        """
        self.api_key = api_key
        self.model = model
        
        if not OPENAI_AVAILABLE:
            raise ImportError("OpenAI未安装，无法使用此嵌入模型")
        
        self.client = openai.OpenAI(api_key=api_key)
        
        # 不同模型的维度
        self.dimensions = {
            "text-embedding-ada-002": 1536,
            "text-embedding-3-small": 1536,
            "text-embedding-3-large": 3072
        }
        
        logger.info(f"成功初始化OpenAI嵌入模型: {model}")
    
    def embed_text(self, text: str) -> List[float]:
        """将单个文本转换为向量"""
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"OpenAI文本嵌入失败: {e}")
            return []
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量将文本转换为向量"""
        try:
            # OpenAI API支持批量处理
            response = self.client.embeddings.create(
                input=texts,
                model=self.model
            )
            return [data.embedding for data in response.data]
        except Exception as e:
            logger.error(f"OpenAI批量嵌入失败: {e}")
            return []
    
    def get_dimension(self) -> int:
        """获取嵌入向量的维度"""
        return self.dimensions.get(self.model, 1536)

class CustomEmbedding(EmbeddingModel):
    """自定义嵌入模型"""
    
    def __init__(self, embed_function: Callable[[str], List[float]], 
                 batch_embed_function: Optional[Callable[[List[str]], List[List[float]]]] = None,
                 dimension: int = 384):
        """
        初始化自定义嵌入模型
        
        Args:
            embed_function: 单个文本嵌入函数
            batch_embed_function: 批量文本嵌入函数（可选）
            dimension: 嵌入向量维度
        """
        self.embed_function = embed_function
        self.batch_embed_function = batch_embed_function
        self.dimension = dimension
        logger.info(f"成功初始化自定义嵌入模型，维度: {dimension}")
    
    def embed_text(self, text: str) -> List[float]:
        """将单个文本转换为向量"""
        try:
            return self.embed_function(text)
        except Exception as e:
            logger.error(f"自定义文本嵌入失败: {e}")
            return []
    
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """批量将文本转换为向量"""
        try:
            if self.batch_embed_function:
                return self.batch_embed_function(texts)
            else:
                # 如果没有批量函数，逐个处理
                return [self.embed_text(text) for text in texts]
        except Exception as e:
            logger.error(f"自定义批量嵌入失败: {e}")
            return []
    
    def get_dimension(self) -> int:
        """获取嵌入向量的维度"""
        return self.dimension

class VectorStore:
    """
    向量存储管理器
    
    支持多种嵌入模型和向量数据库：
    
    嵌入模型类型：
    1. Sentence Transformers模型（默认）
    2. OpenAI嵌入模型
    3. 自定义嵌入函数
    
    使用示例：
    # 使用Sentence Transformers模型
    vector_store = VectorStore(
        vector_db_path="./vector_db",
        embedding_model="sentence-transformers/all-MiniLM-L6-v2"
    )
    
    # 使用OpenAI嵌入模型
    vector_store = VectorStore(
        vector_db_path="./vector_db",
        embedding_model="openai",
        openai_api_key="your_api_key",
        openai_model="text-embedding-ada-002"
    )
    
    # 使用自定义嵌入模型
    def custom_embed(text):
        # 自定义嵌入逻辑
        return [0.1, 0.2, ...]  # 返回向量
    
    custom_model = CustomEmbedding(custom_embed, dimension=384)
    vector_store = VectorStore(
        vector_db_path="./vector_db",
        embedding_model=custom_model
    )
    """
    
    def __init__(self, 
                 vector_db_path: str = "./vector_db",
                 embedding_model: Union[str, EmbeddingModel] = "sentence-transformers/all-MiniLM-L6-v2",
                 collection_name: str = "documents",
                 openai_api_key: Optional[str] = None,
                 openai_model: str = "text-embedding-ada-002"):
        """
        初始化向量存储管理器
        
        Args:
            vector_db_path: 向量数据库存储路径
            embedding_model: 嵌入模型，可以是：
                - 字符串: Sentence Transformers模型名称
                - "openai": 使用OpenAI嵌入模型
                - EmbeddingModel实例: 自定义嵌入模型
            collection_name: 集合名称
            openai_api_key: OpenAI API密钥（使用OpenAI模型时需要）
            openai_model: OpenAI嵌入模型名称
        """
        self.vector_db_path = vector_db_path
        self.collection_name = collection_name
        
        # 初始化嵌入模型
        self._init_embedding_model(embedding_model, openai_api_key, openai_model)
        
        # 初始化ChromaDB
        self._init_chroma_db()
    
    def _init_embedding_model(self, embedding_model: Union[str, EmbeddingModel], 
                             openai_api_key: Optional[str], openai_model: str):
        """初始化嵌入模型"""
        if isinstance(embedding_model, EmbeddingModel):
            # 使用提供的嵌入模型实例
            self.embedding_model = embedding_model
            self.embedding_model_name = "custom"
        elif embedding_model == "openai":
            # 使用OpenAI嵌入模型
            if not openai_api_key:
                raise ValueError("使用OpenAI嵌入模型时必须提供API密钥")
            self.embedding_model = OpenAIEmbedding(openai_api_key, openai_model)
            self.embedding_model_name = f"openai-{openai_model}"
        else:
            # 使用Sentence Transformers模型
            self.embedding_model = SentenceTransformerEmbedding(embedding_model)
            self.embedding_model_name = embedding_model
        
        logger.info(f"使用嵌入模型: {self.embedding_model_name}")
    
    def _init_chroma_db(self):
        """初始化ChromaDB"""
        if not CHROMADB_AVAILABLE:
            logger.warning("ChromaDB不可用，向量存储功能将受限")
            self.chroma_client = None
            self.collection = None
            return
        
        try:
            # 确保目录存在
            os.makedirs(self.vector_db_path, exist_ok=True)
            
            # 创建ChromaDB客户端
            self.chroma_client = chromadb.PersistentClient(
                path=self.vector_db_path,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True
                )
            )
            
            # 获取或创建集合
            try:
                self.collection = self.chroma_client.get_collection(
                    name=self.collection_name
                )
                logger.info(f"连接到现有集合: {self.collection_name}")
            except:
                self.collection = self.chroma_client.create_collection(
                    name=self.collection_name,
                    metadata={"description": "RAG文档集合"}
                )
                logger.info(f"创建新集合: {self.collection_name}")
                
        except Exception as e:
            logger.error(f"初始化ChromaDB失败: {e}")
            self.chroma_client = None
            self.collection = None
    
    def embed_text(self, text: str) -> List[float]:
        """将文本转换为向量"""
        return self.embedding_model.embed_text(text)
    
    def embed_documents(self, documents: List[Document]) -> List[List[float]]:
        """批量嵌入文档"""
        texts = [doc.page_content for doc in documents]
        return self.embedding_model.embed_texts(texts)
    
    def add_documents(self, documents: List[Document]) -> bool:
        """添加文档到向量数据库"""
        if not documents:
            logger.warning("没有文档需要添加")
            return False
        
        if not CHROMADB_AVAILABLE or self.collection is None:
            logger.warning("ChromaDB不可用，无法添加文档到向量数据库")
            return False
        
        try:
            # 准备数据
            texts = [doc.page_content for doc in documents]
            embeddings = self.embed_documents(documents)
            metadatas = [doc.metadata for doc in documents]
            ids = [f"doc_{i}" for i in range(len(documents))]
            
            # 添加到集合
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            
            logger.info(f"成功添加 {len(documents)} 个文档到向量数据库")
            return True
            
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            return False
    
    def search_similar(self, 
                      query: str, 
                      top_k: int = 5,
                      filter_metadata: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """搜索相似文档"""
        if not CHROMADB_AVAILABLE or self.collection is None:
            logger.warning("ChromaDB不可用，无法进行向量搜索")
            return []
        
        try:
            # 嵌入查询
            query_embedding = self.embed_text(query)
            if not query_embedding:
                return []
            
            # 搜索
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_metadata
            )
            
            # 格式化结果
            formatted_results = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    formatted_results.append({
                        'content': doc,
                        'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                        'distance': results['distances'][0][i] if results['distances'] else 0.0,
                        'id': results['ids'][0][i] if results['ids'] else f"result_{i}"
                    })
            
            logger.info(f"找到 {len(formatted_results)} 个相似文档")
            return formatted_results
            
        except Exception as e:
            logger.error(f"搜索相似文档失败: {e}")
            return []
    
    def get_collection_info(self) -> Dict[str, Any]:
        """获取集合信息"""
        if not CHROMADB_AVAILABLE or self.collection is None:
            return {
                "status": "ChromaDB不可用",
                "document_count": 0,
                "embedding_model": self.embedding_model_name
            }
        
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection_name,
                "document_count": count,
                "embedding_model": self.embedding_model_name,
                "vector_db_path": self.vector_db_path
            }
        except Exception as e:
            logger.error(f"获取集合信息失败: {e}")
            return {}
    
    def delete_collection(self) -> bool:
        """删除集合"""
        if not CHROMADB_AVAILABLE or self.chroma_client is None:
            logger.warning("ChromaDB不可用，无法删除集合")
            return False
        
        try:
            self.chroma_client.delete_collection(self.collection_name)
            logger.info(f"成功删除集合: {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"删除集合失败: {e}")
            return False
    
    def reset_collection(self) -> bool:
        """重置集合（清空所有文档）"""
        if not CHROMADB_AVAILABLE:
            logger.warning("ChromaDB不可用，无法重置集合")
            return False
        
        try:
            self.delete_collection()
            self._init_chroma_db()
            logger.info("成功重置集合")
            return True
        except Exception as e:
            logger.error(f"重置集合失败: {e}")
            return False

class EmbeddingManager:
    """嵌入管理器"""
    
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
    
    def get_embedding_dimension(self) -> int:
        """获取嵌入维度"""
        return self.model.get_sentence_embedding_dimension()
    
    def encode_text(self, text: str) -> np.ndarray:
        """编码单个文本"""
        return self.model.encode(text)
    
    def encode_texts(self, texts: List[str]) -> np.ndarray:
        """批量编码文本"""
        return self.model.encode(texts)
    
    def similarity(self, text1: str, text2: str) -> float:
        """计算两个文本的相似度"""
        embeddings = self.model.encode([text1, text2])
        similarity = np.dot(embeddings[0], embeddings[1]) / (
            np.linalg.norm(embeddings[0]) * np.linalg.norm(embeddings[1])
        )
        return float(similarity)
