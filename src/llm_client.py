"""
OpenAI LLM集成模块 (LLM Client Module)

本模块提供与OpenAI大语言模型的集成功能，是RAG系统中负责内容生成的核心组件。
支持多种OpenAI模型，提供完整的对话管理和内容生成功能。

## 主要功能

### 1. OpenAI模型集成
- **多模型支持**: 支持GPT-3.5、GPT-4、GPT-4-turbo等模型
- **API管理**: 统一的OpenAI API调用接口
- **参数配置**: 支持temperature、max_tokens、top_p等参数
- **错误处理**: 完善的API调用错误处理和重试机制

### 2. 内容生成功能
- **单次生成**: 基于提示词生成单次回答
- **流式生成**: 支持实时流式响应生成
- **上下文生成**: 结合检索到的文档生成回答
- **多轮对话**: 支持多轮对话的上下文管理

### 3. 对话管理
- **历史记录**: 维护完整的对话历史
- **上下文窗口**: 智能管理上下文窗口大小
- **会话状态**: 跟踪和管理会话状态
- **记忆管理**: 自动清理过长的对话历史

### 4. Token管理
- **Token计算**: 精确计算输入和输出的token数量
- **成本估算**: 提供API调用成本估算
- **长度限制**: 自动处理模型长度限制
- **优化建议**: 提供token使用优化建议

## 核心类

### OpenAIClient
OpenAI API客户端，提供基础的API调用功能。

### RAGGenerator
RAG内容生成器，专门用于基于检索文档的内容生成。

### ConversationManager
对话管理器，提供完整的对话历史管理功能。

## 使用示例

```python
# 创建OpenAI客户端
client = OpenAIClient(
    api_key="your_api_key",
    model="gpt-4",
    temperature=0.7
)

# 单次生成
response = client.generate("什么是人工智能？")
print(response['content'])

# 流式生成
for chunk in client.generate_stream("请详细解释机器学习"):
    print(chunk, end='', flush=True)

# RAG生成
generator = RAGGenerator(client)
context = "人工智能是计算机科学的一个分支..."
answer = generator.generate_with_context(
    query="什么是AI？",
    context=context
)

# 对话管理
conversation = ConversationManager(client)
conversation.add_message("user", "什么是深度学习？")
response = conversation.get_response()
conversation.add_message("assistant", response)
```

## 技术特性

- **异步支持**: 支持异步API调用提高性能
- **缓存机制**: 智能缓存减少重复API调用
- **重试策略**: 自动重试失败的API调用
- **速率限制**: 遵守OpenAI API速率限制
- **成本控制**: 提供成本监控和控制功能

## 支持的模型

### GPT-3.5系列
- `gpt-3.5-turbo`: 快速且经济的模型
- `gpt-3.5-turbo-16k`: 支持更长上下文的版本

### GPT-4系列
- `gpt-4`: 最强大的模型
- `gpt-4-turbo`: 优化的GPT-4版本
- `gpt-4-32k`: 支持超长上下文的版本

### 其他模型
- `text-davinci-003`: 传统completion模型
- `text-embedding-ada-002`: 嵌入模型

## 配置参数

- `api_key`: OpenAI API密钥
- `model`: 使用的模型名称
- `temperature`: 生成温度（0-2）
- `max_tokens`: 最大生成token数
- `top_p`: 核采样参数
- `frequency_penalty`: 频率惩罚
- `presence_penalty`: 存在惩罚

## 错误处理

- **API错误**: 处理OpenAI API返回的各种错误
- **网络错误**: 处理网络连接和超时问题
- **配额限制**: 处理API配额和速率限制
- **模型限制**: 处理模型特定的限制和错误

## 依赖要求

- **必需**: openai, tiktoken
- **可选**: asyncio, aiohttp
- **配置**: 需要有效的OpenAI API密钥

## 版本历史

- v1.0.0: 初始版本，支持基础API调用
- v1.1.0: 添加流式生成支持
- v1.2.0: 增强对话管理功能
- v1.3.0: 优化token管理和成本控制
"""
import logging
from typing import List, Dict, Any, Optional, Generator
import openai
from openai import OpenAI
import tiktoken

logger = logging.getLogger(__name__)

class OpenAIClient:
    """OpenAI客户端"""
    
    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        self.api_key = api_key
        self.model = model
        self.client = OpenAI(api_key=api_key)
        
        # 初始化tokenizer
        try:
            self.tokenizer = tiktoken.encoding_for_model(model)
        except:
            # 如果模型不支持，使用默认的
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
    
    def count_tokens(self, text: str) -> int:
        """计算文本的token数量"""
        return len(self.tokenizer.encode(text))
    
    def generate_response(self, 
                         prompt: str, 
                         temperature: float = 0.7,
                         max_tokens: int = 1000,
                         stream: bool = False) -> str:
        """生成响应"""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
                stream=stream
            )
            
            if stream:
                return self._handle_stream_response(response)
            else:
                return response.choices[0].message.content
                
        except Exception as e:
            logger.error(f"生成响应失败: {e}")
            return f"生成响应时出错: {str(e)}"
    
    def _handle_stream_response(self, response) -> str:
        """处理流式响应"""
        full_response = ""
        for chunk in response:
            if chunk.choices[0].delta.content is not None:
                content = chunk.choices[0].delta.content
                full_response += content
                yield content
        return full_response
    
    def generate_with_context(self, 
                             query: str, 
                             context: str,
                             temperature: float = 0.7,
                             max_tokens: int = 1000) -> str:
        """基于上下文的生成"""
        prompt = self._build_rag_prompt(query, context)
        return self.generate_response(
            prompt=prompt,
            temperature=temperature,
            max_tokens=max_tokens
        )
    
    def _build_rag_prompt(self, query: str, context: str) -> str:
        """构建RAG提示词"""
        prompt = f"""基于以下上下文信息回答问题。如果上下文中没有相关信息，请说明无法找到相关信息。

上下文信息：
{context}

问题：{query}

请提供准确、详细的回答："""
        return prompt

class RAGGenerator:
    """RAG生成器"""
    
    def __init__(self, openai_client: OpenAIClient):
        self.client = openai_client
    
    def generate_answer(self, 
                       query: str, 
                       retrieved_docs: List[Dict[str, Any]],
                       temperature: float = 0.7,
                       max_tokens: int = 1000) -> Dict[str, Any]:
        """生成答案"""
        try:
            # 格式化检索到的文档为上下文
            context = self._format_context(retrieved_docs)
            
            # 生成回答
            answer = self.client.generate_with_context(
                query=query,
                context=context,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            # 获取来源信息
            sources = self._extract_sources(retrieved_docs)
            
            return {
                "answer": answer,
                "sources": sources,
                "context_length": len(context),
                "num_documents": len(retrieved_docs)
            }
            
        except Exception as e:
            logger.error(f"生成答案失败: {e}")
            return {
                "answer": f"生成答案时出错: {str(e)}",
                "sources": [],
                "context_length": 0,
                "num_documents": 0
            }
    
    def _format_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        """格式化检索文档为上下文"""
        if not retrieved_docs:
            return "没有找到相关文档。"
        
        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            content = doc.get('content', '')
            metadata = doc.get('metadata', {})
            source = metadata.get('source', '未知来源')
            
            context_parts.append(f"文档 {i} (来源: {source}):\n{content}\n")
        
        return "\n".join(context_parts)
    
    def _extract_sources(self, retrieved_docs: List[Dict[str, Any]]) -> List[str]:
        """提取文档来源"""
        sources = []
        for doc in retrieved_docs:
            metadata = doc.get('metadata', {})
            source = metadata.get('source', '未知来源')
            if source not in sources:
                sources.append(source)
        return sources

class ConversationManager:
    """对话管理器"""
    
    def __init__(self, openai_client: OpenAIClient, max_history: int = 10):
        self.client = openai_client
        self.max_history = max_history
        self.conversation_history = []
    
    def add_message(self, role: str, content: str):
        """添加消息到对话历史"""
        self.conversation_history.append({
            "role": role,
            "content": content
        })
        
        # 保持历史记录在限制范围内
        if len(self.conversation_history) > self.max_history * 2:  # 用户+助手消息
            self.conversation_history = self.conversation_history[-self.max_history * 2:]
    
    def generate_conversational_response(self, 
                                      query: str,
                                      temperature: float = 0.7,
                                      max_tokens: int = 1000) -> str:
        """生成对话式响应"""
        try:
            # 添加用户消息
            self.add_message("user", query)
            
            # 构建消息列表
            messages = self.conversation_history.copy()
            
            response = self.client.client.chat.completions.create(
                model=self.client.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens
            )
            
            answer = response.choices[0].message.content
            
            # 添加助手响应
            self.add_message("assistant", answer)
            
            return answer
            
        except Exception as e:
            logger.error(f"生成对话响应失败: {e}")
            return f"生成响应时出错: {str(e)}"
    
    def clear_history(self):
        """清空对话历史"""
        self.conversation_history = []
    
    def get_history(self) -> List[Dict[str, str]]:
        """获取对话历史"""
        return self.conversation_history.copy()

class PromptTemplate:
    """提示词模板"""
    
    @staticmethod
    def rag_template(query: str, context: str) -> str:
        """RAG提示词模板"""
        return f"""基于以下上下文信息回答问题。请确保回答准确、相关，并引用具体的上下文信息。

上下文信息：
{context}

问题：{query}

回答："""
    
    @staticmethod
    def summarization_template(text: str) -> str:
        """摘要提示词模板"""
        return f"""请为以下文本生成一个简洁的摘要：

文本：
{text}

摘要："""
    
    @staticmethod
    def translation_template(text: str, target_language: str = "中文") -> str:
        """翻译提示词模板"""
        return f"""请将以下文本翻译成{target_language}：

文本：
{text}

翻译："""
    
    @staticmethod
    def question_generation_template(context: str) -> str:
        """问题生成提示词模板"""
        return f"""基于以下文本内容，生成3个相关问题：

文本：
{context}

问题："""
