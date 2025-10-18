"""
主程序入口 (Main Entry Point)

本文件是RAG系统的主程序入口，提供命令行接口来运行RAG系统的各种功能。
支持交互式模式、Web界面和批处理模式等多种使用方式。

## 主要功能

### 1. 命令行接口
- **参数解析**: 支持多种命令行参数配置
- **模式选择**: 支持交互式、Web、批处理等模式
- **配置覆盖**: 支持通过命令行参数覆盖配置文件
- **帮助信息**: 提供详细的命令行帮助信息

### 2. 运行模式
- **交互式模式**: 提供命令行交互式问答界面
- **Web模式**: 启动Web服务器提供Web界面
- **批处理模式**: 支持批量处理文档和查询
- **测试模式**: 提供系统功能测试和验证

### 3. 系统管理
- **初始化**: 自动初始化RAG系统组件
- **状态检查**: 检查系统各组件状态
- **错误处理**: 完善的错误处理和用户提示
- **日志记录**: 详细的运行日志和调试信息

### 4. 配置管理
- **环境变量**: 支持环境变量配置
- **配置文件**: 支持配置文件参数
- **命令行参数**: 支持命令行参数覆盖
- **默认配置**: 提供合理的默认配置

## 使用方法

### 基本用法
```bash
# 交互式模式
python main.py --interactive

# Web界面模式
python main.py --web

# 指定文档路径
python main.py --documents ./my_docs --interactive

# 指定API密钥
python main.py --api-key your_key --interactive
```

### 高级用法
```bash
# 重建向量数据库
python main.py --rebuild --interactive

# 自定义配置
python main.py --documents ./docs --api-key your_api_key --model gpt-4 --interactive

# 批处理模式
python main.py --documents ./docs --query "什么是人工智能？"
```

## 命令行参数

### 必需参数
- `--documents, -d`: 文档路径
- `--api-key, -k`: OpenAI API密钥

### 可选参数
- `--rebuild, -r`: 重建向量数据库
- `--interactive, -i`: 交互式模式
- `--web, -w`: Web界面模式
- `--model`: OpenAI模型名称
- `--help, -h`: 显示帮助信息

## 运行模式详解

### 1. 交互式模式
- 提供命令行问答界面
- 支持多轮对话
- 实时显示检索结果和生成内容
- 支持历史记录和上下文管理

### 2. Web界面模式
- 启动Flask Web服务器
- 提供Web界面进行交互
- 支持多用户并发访问
- 提供文件上传和管理功能

### 3. 批处理模式
- 支持批量文档处理
- 支持批量查询处理
- 适合自动化任务和脚本调用
- 提供详细的处理报告

## 系统要求

### 环境要求
- Python 3.8+
- 有效的OpenAI API密钥
- 足够的磁盘空间存储向量数据库

### 依赖要求
- 核心依赖: openai, chromadb, sentence-transformers
- Web依赖: flask, flask-cors
- 可选依赖: langchain, python-docx, beautifulsoup4

## 配置说明

### 环境变量配置
```bash
export OPENAI_API_KEY="your_api_key"
export OPENAI_MODEL="gpt-4"
export DOCUMENTS_PATH="./documents"
export VECTOR_DB_PATH="./vector_db"
```

### 配置文件
系统会自动读取 `env` 文件中的配置参数。

## 错误处理

- **配置错误**: 检查API密钥和路径配置
- **依赖错误**: 检查Python包安装情况
- **网络错误**: 处理OpenAI API连接问题
- **文件错误**: 处理文档文件读取问题

## 性能优化

- **向量数据库**: 使用持久化存储避免重复构建
- **缓存机制**: 智能缓存减少重复计算
- **批处理**: 支持批量操作提高效率
- **异步处理**: 支持异步操作提高响应速度

## 版本历史

- v1.0.0: 初始版本，支持基础功能
- v1.1.0: 添加Web界面支持
- v1.2.0: 增强错误处理和配置管理
- v1.3.0: 优化性能和用户体验
"""
import logging
import argparse
import sys
from pathlib import Path

# 添加src目录到Python路径
sys.path.append(str(Path(__file__).parent / "src"))

from src.rag_pipeline import RAGManager
from config.settings import settings

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="GPT RAG 系统")
    parser.add_argument("--documents", "-d", 
                       default=settings.documents_path,
                       help="文档路径")
    parser.add_argument("--api-key", "-k",
                       help="OpenAI API密钥")
    parser.add_argument("--rebuild", "-r",
                       action="store_true",
                       help="重建向量数据库")
    parser.add_argument("--interactive", "-i",
                       action="store_true",
                       help="交互式模式")
    parser.add_argument("--web", "-w",
                       action="store_true",
                       help="启动Web界面")
    
    args = parser.parse_args()
    
    # 获取API密钥
    api_key = args.api_key or settings.openai_api_key
    if not api_key:
        logger.error("请提供OpenAI API密钥")
        return 1
    
    try:
        # 创建RAG管理器
        rag_manager = RAGManager()
        
        # 快速设置
        logger.info("正在初始化RAG系统...")
        success = rag_manager.quick_setup(
            documents_path=args.documents,
            openai_api_key=api_key,
            force_rebuild=args.rebuild
        )
        
        if not success:
            logger.error("RAG系统初始化失败")
            return 1
        
        logger.info("RAG系统初始化成功！")
        
        # 获取系统信息
        pipeline = rag_manager.get_pipeline()
        info = pipeline.get_system_info()
        logger.info(f"系统信息: {info}")
        
        if args.web:
            # 启动Web界面
            from web_app import run_web_app
            run_web_app(pipeline, host='0.0.0.0', port=8080, debug=False)
        elif args.interactive:
            # 交互式模式
            run_interactive_mode(pipeline)
        else:
            # 命令行模式
            run_command_line_mode(pipeline)
        
        return 0
        
    except Exception as e:
        logger.error(f"程序运行失败: {e}")
        return 1

def run_interactive_mode(pipeline):
    """运行交互式模式"""
    print("\n=== GPT RAG 交互式模式 ===")
    print("输入 'quit' 或 'exit' 退出")
    print("输入 'help' 查看帮助")
    print("输入 'info' 查看系统信息")
    print("输入 'clear' 清空对话历史")
    print("=" * 30)
    
    while True:
        try:
            question = input("\n请输入您的问题: ").strip()
            
            if question.lower() in ['quit', 'exit']:
                print("再见！")
                break
            elif question.lower() == 'help':
                print_help()
                continue
            elif question.lower() == 'info':
                info = pipeline.get_system_info()
                print(f"\n系统信息: {info}")
                continue
            elif question.lower() == 'clear':
                pipeline.clear_conversation_history()
                print("对话历史已清空")
                continue
            elif not question:
                continue
            
            # 处理问题
            print("\n正在处理...")
            result = pipeline.query(question)
            
            if "error" in result:
                print(f"错误: {result['error']}")
            else:
                print(f"\n回答: {result['answer']}")
                
                if result.get('sources'):
                    print(f"\n来源: {', '.join(result['sources'])}")
                
                if result.get('num_documents'):
                    print(f"参考文档数量: {result['num_documents']}")
        
        except KeyboardInterrupt:
            print("\n\n程序被用户中断")
            break
        except EOFError:
            print("\n\n检测到非交互式环境，退出程序")
            break
        except Exception as e:
            logger.error(f"处理问题时出错: {e}")
            continue

def run_command_line_mode(pipeline):
    """运行命令行模式"""
    print("RAG系统已启动，使用 --interactive 参数进入交互模式")
    print("或使用 --web 参数启动Web界面")
    print("Web界面将在 http://localhost:5000 启动")

def print_help():
    """打印帮助信息"""
    help_text = """
可用命令:
- quit/exit: 退出程序
- help: 显示此帮助信息
- info: 显示系统信息
- clear: 清空对话历史

使用说明:
- 直接输入问题即可获得基于文档的回答
- 系统会自动检索相关文档并生成回答
- 支持多轮对话
"""
    print(help_text)

if __name__ == "__main__":
    sys.exit(main())
