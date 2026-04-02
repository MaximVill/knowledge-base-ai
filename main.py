"""
Obsidian Knowledge Base AI Server
Optimized version with professional UI
"""
import os
import sys
import shutil
import hashlib
import argparse
import json
import zipfile
import subprocess
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional, Dict
from datetime import datetime
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import chromadb
import ollama
import httpx

# ============================================================================
# CONFIGURATION
# ============================================================================

BASE_DIR = Path(__file__).parent
CHROMA_DB_PATH = BASE_DIR / "chroma_db"
UPLOADED_FILES_PATH = BASE_DIR / "uploaded_vault"
CACHE_FILE = BASE_DIR / ".file_cache.json"
FOLDERS_CONFIG_FILE = BASE_DIR / ".folders_config.json"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = "qwen2.5:1.5b"  # Быстрая модель (1GB) - мгновенные ответы
OLLAMA_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")  # Модель для эмбеддингов

# ============================================================================
# GLOBAL STATE
# ============================================================================

indexed_folders: Dict[str, Path] = {}
chroma_client = None
collection = None
processed_files_cache = {}
ollama_logs: List[Dict] = []
ollama_process: Optional[subprocess.Popen] = None
OLLAMA_LOG_MAX_LINES = 100
CACHE_SAVE_INTERVAL = 1  # Сохранять кэш каждые N файлов

indexing_status = {
    "is_indexing": False,
    "progress": 100,
    "message": "Idle",
    "current_file": "",
    "current_folder": "",
    "total_files": 0,
    "processed_files": 0,
    "completed": True,
    "new_files_detected": False,
}

INIT_MODE = "normal"

# ============================================================================
# PYDANTIC MODELS
# ============================================================================


class QueryRequest(BaseModel):
    query: str
    n_results: int = 5


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    used_internet: bool = False


class GenerateRequest(BaseModel):
    prompt: str
    system_prompt: Optional[str] = "Ты полезный ассистент. Пиши качественные, развёрнутые ответы на русском языке."
    max_tokens: Optional[int] = None


class GenerateResponse(BaseModel):
    text: str
    model: str


class FileInfo(BaseModel):
    filename: str
    path: str
    size: int
    modified: float


class FileListResponse(BaseModel):
    files: List[FileInfo]


class FileOperationResponse(BaseModel):
    success: bool
    message: str


class IndexingStatus(BaseModel):
    is_indexing: bool
    progress: int
    message: str
    current_file: str
    current_folder: str
    total_files: int
    processed_files: int
    completed: bool = False
    new_files_detected: bool = False


class FolderInfo(BaseModel):
    name: str
    path: str
    file_count: int


class FolderListResponse(BaseModel):
    folders: List[FolderInfo]


class AddFolderRequest(BaseModel):
    path: str
    name: Optional[str] = None


class OllamaStatus(BaseModel):
    is_running: bool
    models: List[str]
    host: str
    message: str


class OllamaLogEntry(BaseModel):
    timestamp: str
    level: str
    message: str


class OllamaLogsResponse(BaseModel):
    logs: List[OllamaLogEntry]
    is_running: bool


# ============================================================================
# LIFESPAN MANAGEMENT
# ============================================================================


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    global indexing_status

    log("Инициализация системы...")
    log(f"Режим: {INIT_MODE}")

    load_folders_config()
    UPLOADED_FILES_PATH.mkdir(exist_ok=True)
    
    # При reset/reindex не инициализируем базу заранее - это сделает run_indexing
    if INIT_MODE in ("reset", "reindex"):
        log("База будет инициализирована при индексации")
    else:
        init_chroma_db()

    folders_info = list(indexed_folders.keys()) if indexed_folders else "Нет папок"
    log(f"Папки: {folders_info}")
    
    # Загружаем кэш и проверяем статус
    load_cache()
    log(f"Кэш загружен: {len(processed_files_cache)} файлов")
    
    # При reset/reindex всегда запускаем индексацию
    if INIT_MODE in ("reset", "reindex"):
        log("Запуск индексации...")
        import threading
        thread = threading.Thread(target=run_indexing, daemon=True)
        thread.start()
    else:
        # Проверяем количество документов в ChromaDB
        if collection:
            db_count = collection.count()
            log(f"Документов в базе: {db_count}")
            
            # Если кэш и база не пустые - считаем что всё загружено
            if len(processed_files_cache) > 0 and db_count > 0:
                indexing_status["completed"] = True
                indexing_status["progress"] = 100
                indexing_status["new_files_detected"] = False
                log("Все файлы уже загружены")
            else:
                # Запускаем индексацию только если база пустая
                log("Запуск индексации...")
                import threading
                thread = threading.Thread(target=run_indexing, daemon=True)
                thread.start()
        else:
            log("Запуск индексации...")
            import threading
            thread = threading.Thread(target=run_indexing, daemon=True)
            thread.start()

    log("Сервер запущен")

    yield

    log("Остановка сервера...")


def run_indexing():
    """Run indexing in background thread"""
    global indexing_status

    try:
        indexing_status["is_indexing"] = True
        indexing_status["message"] = "Starting indexing..."
        indexing_status["completed"] = False
        indexing_status["new_files_detected"] = False
        indexing_status["progress"] = 0

        if INIT_MODE == "reset":
            log("=== MODE: RESET ===")
            reset_chroma_db()
            clear_cache()
            for name, path in indexed_folders.items():
                if path.exists():
                    log(f"Indexing: {name}")
                    indexing_status["current_folder"] = name
                    process_markdown_files(path, force_reindex=True, folder_name=name)
            save_cache()

        elif INIT_MODE == "reindex":
            log("=== MODE: REINDEX ===")
            load_cache()
            # Сбрасываем кэш поиска — нужно перестроить
            global file_metadata_cache_dirty
            file_metadata_cache_dirty = True
            for name, path in indexed_folders.items():
                if path.exists():
                    log(f"Reindexing: {name}")
                    indexing_status["current_folder"] = name
                    process_markdown_files(path, force_reindex=True, folder_name=name)
            save_cache()

        else:
            log("=== MODE: NORMAL ===")
            load_cache()
            log(f"Cache loaded: {len(processed_files_cache)} files")

            if not indexed_folders:
                indexing_status["message"] = "No folders configured"
                indexing_status["is_indexing"] = False
                indexing_status["completed"] = True
                indexing_status["progress"] = 100
                return

            for name, path in indexed_folders.items():
                if path.exists():
                    log(f"Indexing: {name}")
                    indexing_status["current_folder"] = name
                    process_markdown_files(path, force_reindex=False, folder_name=name)
                else:
                    log(f"Folder not found: {name}")

            indexing_status["message"] = "Indexing complete"
            indexing_status["completed"] = True
            indexing_status["progress"] = 100
            save_cache()
            log(f"Cache saved: {len(processed_files_cache)} files")

    except Exception as e:
        log(f"ERROR: {e}", "ERROR")
        indexing_status["message"] = f"Error: {e}"
        indexing_status["completed"] = True
        indexing_status["progress"] = 100
    finally:
        indexing_status["is_indexing"] = False


# ============================================================================
# FASTAPI APP
# ============================================================================

app = FastAPI(title="Knowledge Base AI", lifespan=lifespan)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================


def log(message: str, level: str = "INFO"):
    """Log message to console"""
    timestamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{timestamp}] {level}: {message}")
    sys.stdout.flush()


def init_chroma_db():
    """Initialize ChromaDB"""
    global chroma_client, collection
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    # Используем cosine similarity для эмбеддингов
    collection = chroma_client.get_or_create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"}
    )


def reset_chroma_db():
    """Reset ChromaDB"""
    global chroma_client, collection, processed_files_cache
    processed_files_cache = {}
    if CHROMA_DB_PATH.exists():
        shutil.rmtree(CHROMA_DB_PATH)
        log(f"Deleted database: {CHROMA_DB_PATH}")
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))
    # Используем cosine similarity для эмбеддингов
    collection = chroma_client.create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"}
    )
    log("Database recreated with new embeddings (cosine similarity)")


def load_cache():
    """Load file cache"""
    global processed_files_cache
    if CACHE_FILE.exists():
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            processed_files_cache = json.load(f)
        log(f"Cache loaded: {len(processed_files_cache)} files")


def save_cache():
    """Save file cache"""
    try:
        with open(CACHE_FILE, "w", encoding="utf-8") as f:
            json.dump(processed_files_cache, f, ensure_ascii=False, indent=2)
        log(f"Cache saved: {len(processed_files_cache)} files")
    except Exception as e:
        log(f"Cache save error: {e}", "ERROR")


def clear_cache():
    """Clear file cache"""
    global processed_files_cache
    if CACHE_FILE.exists():
        CACHE_FILE.unlink()
    processed_files_cache = {}


def load_folders_config():
    """Load folders configuration"""
    global indexed_folders
    if FOLDERS_CONFIG_FILE.exists():
        with open(FOLDERS_CONFIG_FILE, "r", encoding="utf-8") as f:
            config = json.load(f)
            for name, path in config.items():
                indexed_folders[name] = Path(path)
        log(f"Loaded folders: {len(indexed_folders)}")


def save_folders_config():
    """Save folders configuration"""
    config = {name: str(path) for name, path in indexed_folders.items()}
    with open(FOLDERS_CONFIG_FILE, "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)


def count_md_files(folder_path: Path) -> int:
    """Count markdown files in folder"""
    if not folder_path.exists():
        return 0
    return len(list(folder_path.rglob("*.md")))


def add_folder(path: str, name: Optional[str] = None) -> Path:
    """Add folder for indexing"""
    folder_path = Path(path)
    if not folder_path.exists():
        raise ValueError(f"Folder not found: {path}")
    if not folder_path.is_dir():
        raise ValueError(f"Not a directory: {path}")
    folder_name = name or folder_path.name or "Unnamed"
    indexed_folders[folder_name] = folder_path
    save_folders_config()
    return folder_path


def remove_folder(name: str) -> bool:
    """Remove folder from indexing"""
    if name in indexed_folders:
        del indexed_folders[name]
        save_folders_config()
        return True
    return False


# ============================================================================
# OLLAMA MANAGEMENT
# ============================================================================


def add_ollama_log(level: str, message: str):
    """Add Ollama log entry"""
    global ollama_logs
    timestamp = datetime.now().strftime("%H:%M:%S")
    ollama_logs.append({"timestamp": timestamp, "level": level, "message": message})
    if len(ollama_logs) > OLLAMA_LOG_MAX_LINES:
        ollama_logs = ollama_logs[-OLLAMA_LOG_MAX_LINES:]


def check_ollama_status() -> bool:
    """Check if Ollama is running"""
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        client.list()
        return True
    except Exception:
        return False


def get_ollama_models() -> List[str]:
    """Get list of Ollama models"""
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        response = client.list()
        return [m.model for m in response.models] if hasattr(response, 'models') else []
    except Exception:
        return []


def start_ollama_server() -> bool:
    """Start Ollama server"""
    global ollama_process
    try:
        if check_ollama_status():
            add_ollama_log("INFO", "Ollama already running")
            return True

        ollama_process = subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        )
        add_ollama_log("INFO", "Starting Ollama server...")

        import time
        time.sleep(3)

        if check_ollama_status():
            add_ollama_log("INFO", "Ollama server started")
            return True
        else:
            add_ollama_log("ERROR", "Failed to start Ollama server")
            return False
    except Exception as e:
        add_ollama_log("ERROR", f"Error starting Ollama: {e}")
        return False


def stop_ollama_server() -> bool:
    """Stop Ollama server"""
    try:
        subprocess.run(["taskkill", "/F", "/IM", "ollama.exe"], capture_output=True, timeout=10)
        add_ollama_log("INFO", "Ollama server stopped")
        return True
    except Exception as e:
        add_ollama_log("ERROR", f"Error stopping Ollama: {e}")
        return False


# ============================================================================
# FILE PROCESSING
# ============================================================================


def get_file_hash(file_path: Path) -> str:
    """Calculate file hash"""
    with open(file_path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def is_text_file(file_path: Path, max_bytes: int = 8192) -> bool:
    """Check if file is text (not binary)"""
    try:
        with open(file_path, 'rb') as f:
            chunk = f.read(max_bytes)
            try:
                chunk.decode('utf-8')
                return True
            except UnicodeDecodeError:
                text_chars = bytearray({7, 8, 9, 10, 12, 13, 27} | set(range(0x20, 0x100)) - {0x7f})
                non_text = chunk.translate(None, text_chars)
                return len(non_text) / len(chunk) <= 0.30 if chunk else True
    except Exception:
        return False


def extract_text_from_md(file_path: Path) -> str:
    """Extract text from markdown file"""
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    lines = content.split("\n")
    in_frontmatter = False
    text_lines = []

    for i, line in enumerate(lines):
        if i == 0 and line.strip() == "---":
            in_frontmatter = True
            continue
        if in_frontmatter:
            if line.strip() == "---":
                in_frontmatter = False
            continue
        text_lines.append(line)

    return "\n".join(text_lines)


# Кэш эмбеддингов для поиска (query_hash -> embedding)
embedding_cache = {}
EMBEDDING_CACHE_MAX_SIZE = 1000


def embed_text(text: str, use_cache: bool = True) -> List[float]:
    """Create text embedding via Ollama with caching"""
    global embedding_cache
    
    # Создаём хэш запроса для кэширования
    text_hash = hashlib.md5(text.encode()).hexdigest()
    
    # Проверяем кэш
    if use_cache and text_hash in embedding_cache:
        log(f"Embedding cache hit for: {text[:30]}...")
        return embedding_cache[text_hash]
    
    try:
        client = ollama.Client(host=OLLAMA_HOST)
        log(f"Creating embedding with model: {OLLAMA_EMBED_MODEL}, text: {text[:50]}...")
        response = client.embeddings(model=OLLAMA_EMBED_MODEL, prompt=text)
        embedding = response.get("embedding", [])

        # Проверка на пустой эмбеддинг
        if not embedding:
            log(f"WARNING: Empty embedding for text: {text[:50]}", "WARN")
        else:
            log(f"Embedding created: {len(embedding)} dimensions")
            # Сохраняем в кэш
            if use_cache:
                embedding_cache[text_hash] = embedding
                # Ограничиваем размер кэша
                if len(embedding_cache) > EMBEDDING_CACHE_MAX_SIZE:
                    # Удаляем первые 10% записей
                    keys_to_remove = list(embedding_cache.keys())[:max(1, len(embedding_cache) // 10)]
                    for key in keys_to_remove:
                        del embedding_cache[key]

        return embedding
    except Exception as e:
        log(f"Embedding error: {e}", "ERROR")
        raise


def split_text_into_chunks(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    if not chunks and text.strip():
        chunks = [text]
    return chunks


def process_markdown_files(vault_path: Path, force_reindex: bool = False, folder_name: str = ""):
    """Process markdown files and add to ChromaDB with batch operations"""
    global processed_files_cache, indexing_status

    valid_extensions = {'.md', '.txt', '.markdown', '.mdown'}
    all_files = []
    for ext in valid_extensions:
        all_files.extend(vault_path.rglob(f"*{ext}"))

    md_files = [f for f in all_files if f.is_file() and is_text_file(f)]
    processed_count = 0
    skipped_count = 0
    new_files_count = 0

    indexing_status["total_files"] = len(md_files)
    indexing_status["processed_files"] = 0
    indexing_status["current_folder"] = folder_name

    # Batch data for ChromaDB
    batch_ids = []
    batch_embeddings = []
    batch_documents = []
    batch_metadatas = []
    BATCH_SIZE = 50

    def flush_batch():
        nonlocal batch_ids, batch_embeddings, batch_documents, batch_metadatas
        if batch_ids:
            try:
                collection.add(
                    ids=batch_ids,
                    embeddings=batch_embeddings,
                    documents=batch_documents,
                    metadatas=batch_metadatas
                )
                log(f"Batch saved: {len(batch_ids)} chunks")
            except Exception as e:
                log(f"Error saving batch: {e}", "ERROR")
            batch_ids = []
            batch_embeddings = []
            batch_documents = []
            batch_metadatas = []

    for i, file_path in enumerate(md_files):
        file_hash = get_file_hash(file_path)
        file_id = str(file_path)

        indexing_status["current_file"] = file_path.name
        indexing_status["processed_files"] = i + 1
        indexing_status["progress"] = int(((i + 1) / len(md_files)) * 100) if md_files else 0

        if not force_reindex and file_id in processed_files_cache and processed_files_cache[file_id] == file_hash:
            skipped_count += 1
            continue

        # Файл новый или изменён
        new_files_count += 1

        try:
            text = extract_text_from_md(file_path)
            chunks = split_text_into_chunks(text)

            for j, chunk in enumerate(chunks):
                chunk_id = f"{file_id}__chunk_{j}"
                metadata = {"source": str(file_path), "chunk": j}
                if folder_name:
                    metadata["folder"] = folder_name

                batch_ids.append(chunk_id)
                batch_embeddings.append(embed_text(chunk))
                batch_documents.append(chunk)
                batch_metadatas.append(metadata)

                # Flush batch when full
                if len(batch_ids) >= BATCH_SIZE:
                    flush_batch()

            processed_files_cache[file_id] = file_hash
            processed_count += 1

            # Сохраняем кэш каждые N файлов для производительности
            if processed_count % CACHE_SAVE_INTERVAL == 0:
                save_cache()

        except Exception as e:
            log(f"Error processing {file_path}: {e}", "ERROR")

    # Flush remaining batch
    flush_batch()

    # Финальное сохранение
    save_cache()

    # Обновляем флаг новых файлов
    if new_files_count > 0:
        indexing_status["new_files_detected"] = True
        log(f"Processed: {processed_count}, Skipped: {skipped_count}, New/Changed: {new_files_count}")
    else:
        log(f"All files up to date. Skipped: {skipped_count}")
    
    # Сбрасываем кэш поиска — нужно перестроить
    global file_metadata_cache_dirty
    file_metadata_cache_dirty = True


# ============================================================================
# SEARCH OPTIMIZATION - WORLD'S BEST SEARCH
# ============================================================================

import re
from collections import defaultdict

# Кэш для поиска файлов (filename -> metadata)
file_metadata_cache = {}
file_metadata_cache_dirty = True  # Флаг: нужно ли перестраивать кэш

# Стоп-слова для русского и английского языков (расширенный список)
STOP_WORDS = {
    # Русские предлоги, союзы, местоимения
    'от', 'и', 'в', 'на', 'с', 'к', 'по', 'о', 'об', 'а', 'но', 'же', 'ли', 'бы',
    'что', 'кто', 'где', 'как', 'когда', 'почему', 'зачем', 'для', 'из', 'под',
    'над', 'перед', 'после', 'без', 'при', 'через', 'между', 'вокруг', 'около',
    'этот', 'эта', 'это', 'эти', 'тот', 'та', 'то', 'те', 'того', 'тому', 'тем', 'том',
    'мой', 'твой', 'его', 'её', 'их', 'наш', 'ваш', 'свой',
    'я', 'ты', 'он', 'она', 'оно', 'мы', 'вы', 'они', 'меня', 'тебя', 'него', 'неё',
    'мне', 'тебе', 'ему', 'ней', 'ним', 'ней', 'нам', 'вам', 'них',
    'есть', 'был', 'была', 'было', 'были', 'будет', 'будут', 'быть', 'будь', 'будто',
    'не', 'ни', 'ну', 'да', 'нет', 'если', 'то', 'тогда', 'чем', 'чтобы',
    'уже', 'ещё', 'только', 'именно', 'как', 'так', 'вот', 'вед', 'же', 'ли',
    'весь', 'вся', 'всё', 'все', 'каждый', 'каждая', 'каждое', 'каждые',
    'сам', 'сама', 'само', 'сами', 'такой', 'такая', 'такое', 'такие',
    'другой', 'другая', 'другое', 'другие', 'который', 'которая', 'которое', 'которые',
    'сделать', 'делать', 'стать', 'становиться', 'казаться', 'казалось',
    'можно', 'нужно', 'надо', 'возможно', 'вероятно', 'действительно',
    'хорошо', 'плохо', 'лучше', 'хуже', 'больше', 'меньше',
    # Английские
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
    'by', 'from', 'up', 'down', 'out', 'off', 'into', 'through', 'during', 'before',
    'after', 'above', 'below', 'between', 'under', 'again', 'further', 'then', 'once',
    'here', 'there', 'when', 'where', 'why', 'how', 'all', 'each', 'few', 'more',
    'most', 'other', 'some', 'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so',
    'than', 'too', 'very', 'just', 'can', 'will', 'should', 'now', 'i', 'me', 'my',
    'myself', 'we', 'our', 'ours', 'you', 'your', 'he', 'him', 'his', 'she', 'her',
    'it', 'its', 'they', 'them', 'their', 'what', 'which', 'who', 'whom', 'this',
    'that', 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
    'have', 'has', 'had', 'having', 'do', 'does', 'did', 'doing', 'would', 'could',
    'ought', 'i\'m', 'you\'re', 'he\'s', 'she\'s', 'it\'s', 'we\'re', 'they\'re',
    'i\'ve', 'you\'ve', 'we\'ve', 'they\'ve', 'i\'d', 'you\'d', 'he\'d', 'she\'d',
    'we\'d', 'they\'d', 'i\'ll', 'you\'ll', 'he\'ll', 'she\'ll', 'we\'ll', 'they\'ll',
    'isn\'t', 'aren\'t', 'wasn\'t', 'weren\'t', 'hasn\'t', 'haven\'t', 'hadn\'t',
    'doesn\'t', 'don\'t', 'didn\'t', 'won\'t', 'wouldn\'t', 'shan\'t', 'shouldn\'t',
    'can\'t', 'cannot', 'couldn\'t', 'mustn\'t', 'let\'s', 'that\'s', 'who\'s',
    'what\'s', 'here\'s', 'there\'s', 'when\'s', 'where\'s', 'why\'s', 'how\'s',
    'get', 'got', 'getting', 'make', 'made', 'making', 'take', 'took', 'taking',
    'come', 'came', 'coming', 'go', 'went', 'going', 'know', 'knew', 'known',
    'think', 'thought', 'thinking', 'see', 'saw', 'seen', 'seeing', 'want', 'wanted',
    'use', 'used', 'using', 'find', 'found', 'finding', 'give', 'gave', 'given',
    'tell', 'told', 'telling', 'ask', 'asked', 'asking', 'work', 'worked', 'working',
    'seem', 'seemed', 'seeming', 'feel', 'felt', 'feeling', 'try', 'tried', 'trying',
    'leave', 'left', 'leaving', 'call', 'called', 'calling',
}

# Синонимы и связанные термины для расширения поиска
SYNONYM_MAP = {
    # Технические термины
    'llm': ['language model', 'нейросеть', 'ai', 'gpt', 'ollama', 'model'],
    'нейросеть': ['llm', 'ai', 'gpt', 'model', 'ollama', 'нейронка'],
    'ai': ['llm', 'нейросеть', 'gpt', 'ollama', 'artificial intelligence'],
    'ollama': ['llm', 'ollama3', 'llama', 'model'],
    'gpt': ['llm', 'нейросеть', 'chatgpt', 'openai'],

    # Установка и настройка
    'установить': ['поставить', 'install', 'setup', 'настроить', 'configure'],
    'поставить': ['установить', 'install', 'setup', 'настроить'],
    'настроить': ['установить', 'configure', 'setup', 'конфигурация'],
    'setup': ['установить', 'поставить', 'настроить', 'install'],
    'install': ['установить', 'поставить', 'setup'],
    'configure': ['настроить', 'конфигурация', 'config', 'настройка'],
    'настройка': ['настроить', 'configure', 'config', 'setup'],
    'конфигурация': ['настроить', 'configure', 'config', 'настройка'],

    # Пароли и доступ
    'пароль': ['password', 'pass', 'auth', 'authentication', 'login', 'доступ', 'credential', 'пароли', 'passwords'],
    'пароли': ['пароль', 'password', 'passwords', 'auth', 'доступ'],
    'password': ['пароль', 'pass', 'auth', 'authentication', 'пароли', 'passwords'],
    'passwords': ['password', 'пароль', 'пароли'],
    'auth': ['пароль', 'password', 'authentication', 'авторизация'],
    'authentication': ['пароль', 'password', 'auth', 'авторизация'],
    'login': ['пароль', 'password', 'auth', 'вход', 'логин'],
    'доступ': ['пароль', 'password', 'access', 'permission'],

    # Git
    'git': ['github', 'repository', 'repo', 'commit', 'push', 'pull'],
    'github': ['git', 'repository', 'repo'],
    'repository': ['git', 'github', 'repo'],
    'commit': ['git', 'push', 'save'],
    'push': ['git', 'commit', 'upload'],
    'pull': ['git', 'download', 'clone'],

    # Файлы и папки
    'файл': ['file', 'document', 'документ'],
    'file': ['файл', 'document'],
    'папка': ['folder', 'directory', 'директория'],
    'folder': ['папка', 'directory'],
    'directory': ['папка', 'folder', 'директория'],

    # Запуск
    'запустить': ['start', 'run', 'открыть', 'launch'],
    'запуск': ['start', 'run', 'launch'],
    'start': ['запустить', 'запуск', 'run', 'begin'],
    'run': ['запустить', 'запуск', 'start', 'execute'],
    'launch': ['запустить', 'запуск', 'start'],
    'открыть': ['open', 'запустить', 'access'],
    'open': ['открыть', 'access'],
}

# Русские окончания для морфологического разбора (упрощённо)
RUSSIAN_ENDINGS = {
    'ы': '', 'и': '', 'я': '', 'ю': '', 'ю': '', 'ем': '', 'ём': '', 'ам': '', 'ям': '',
    'у': '', 'е': '', 'ой': '', 'ей': '', 'ой': '', 'ей': '', 'ой': '', 'ей': '',
    'а': '', 'о': '', '': '',
}

# Английские окончания
ENGLISH_ENDINGS = {
    's': '', 'es': '', 'ies': 'y', 'ed': '', 'ing': '', 'ly': '',
    'ies': 'y', 'es': '', 's': '',
}

# Транслитерация для смешанного поиска
TRANSLIT_MAP = {
    'а': 'a', 'б': 'b', 'в': 'v', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'e', 'ж': 'zh',
    'з': 'z', 'и': 'i', 'й': 'y', 'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'о': 'o',
    'п': 'p', 'р': 'r', 'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'h', 'ц': 'ts',
    'ч': 'ch', 'ш': 'sh', 'щ': 'sch', 'ъ': '', 'ы': 'y', 'ь': '', 'э': 'e', 'ю': 'yu',
    'я': 'ya',
}


def transliterate(text: str) -> str:
    """Транслитерация кириллицы в латиницу"""
    result = []
    for char in text.lower():
        result.append(TRANSLIT_MAP.get(char, char))
    return ''.join(result)


def lemmatize_word(word: str) -> list:
    """
    Упрощённая лемматизация - снятие окончаний
    Возвращает список возможных основ слова
    """
    if not word:
        return []
    
    word_lower = word.lower()
    forms = {word_lower}  # Оригинальная форма
    
    # Для русских слов (проверка по наличию кириллицы)
    if any('\u0400' <= c <= '\u04FF' for c in word_lower):
        # Снимаем русские окончания
        for ending, replacement in RUSSIAN_ENDINGS.items():
            if word_lower.endswith(ending) and len(word_lower) > len(ending) + 1:
                base = word_lower[:-len(ending)] + replacement
                if base:
                    forms.add(base)
        
        # Дополнительные правила для частых форм
        if word_lower.endswith('ами'):
            forms.add(word_lower[:-3])  # словами -> слов
        if word_lower.endswith('иями'):
            forms.add(word_lower[:-4] + 'ия')  # лекциями -> лекция
        if word_lower.endswith('ях'):
            forms.add(word_lower[:-2])  # словах -> слов
        if word_lower.endswith('ям'):
            forms.add(word_lower[:-2])  # словам -> слов
            
    # Для английских слов
    else:
        for ending, replacement in ENGLISH_ENDINGS.items():
            if word_lower.endswith(ending) and len(word_lower) > len(ending) + 1:
                base = word_lower[:-len(ending)] + replacement
                if base:
                    forms.add(base)
        
        # Частные случаи
        if word_lower.endswith('ies'):
            forms.add(word_lower[:-3] + 'y')  # passwords -> passwordy (неверно, но password уже есть)
        if word_lower.endswith('ves'):
            forms.add(word_lower[:-3] + 'f')  # knives -> knife
    
    return list(forms)


def extract_keywords(query: str) -> list:
    """Извлечь ключевые слова из запроса с умной фильтрацией и лемматизацией"""
    # Разбиваем на слова, убираем специальные символы
    words = re.findall(r'\b\w+\b', query.lower())

    # Фильтруем стоп-слова и слишком короткие слова (< 3 символов)
    # Но оставляем важные короткие термины (git, ai, llm, etc.)
    important_short_words = {'git', 'ai', 'llm', 'gpt', 'npm', 'api', 'url', 'io', 'os', 'db', 'css', 'html', 'http', 'https'}
    keywords = []
    
    for w in words:
        if w in STOP_WORDS:
            continue
        if len(w) < 3 and w not in important_short_words:
            continue
        
        # Добавляем лемматизированные формы
        lemmas = lemmatize_word(w)
        keywords.extend(lemmas)
        
        # Добавляем транслитерацию для русских слов
        if any('\u0400' <= c <= '\u04FF' for c in w):
            translit = transliterate(w)
            if translit and translit != w:
                keywords.append(translit)
    
    # Убираем дубликаты, сохраняя порядок
    seen = set()
    unique_keywords = []
    for kw in keywords:
        if kw not in seen and len(kw) >= 2:
            seen.add(kw)
            unique_keywords.append(kw)

    return unique_keywords


def expand_keywords_with_synonyms(keywords: list) -> list:
    """Расширить ключевые слова синонимами для лучшего поиска"""
    expanded = set(keywords)
    
    for kw in keywords:
        # Добавляем синонимы
        if kw in SYNONYM_MAP:
            expanded.update(SYNONYM_MAP[kw])
        
        # Добавляем варианты написания
        expanded.add(kw.lower())
        expanded.add(kw.upper())
        expanded.add(kw.capitalize())
    
    return list(expanded)


def normalize_text(text: str) -> str:
    """Нормализовать текст для поиска (приведение к нижнему регистру, удаление лишних пробелов)"""
    text = text.lower().strip()
    text = re.sub(r'\s+', ' ', text)  # Удаление лишних пробелов
    text = re.sub(r'[^\w\s\-\.]', '', text)  # Удаление специальных символов, кроме - и .
    return text


def calculate_relevance_score(doc_text: str, keywords: list, filename: str = "", titles: list = None, folder_name: str = "") -> dict:
    """
    Умный расчёт релевантности документа запросу
    Возвращает: {score, matches, best_match_position}
    """
    doc_lower = doc_text.lower() if doc_text else ""
    filename_lower = filename.lower() if filename else ""
    titles_lower = [t.lower() for t in (titles or [])]
    folder_lower = folder_name.lower() if folder_name else ""

    total_score = 0
    matches = []
    best_position = len(doc_text) if doc_text else 0

    # === 1. Поиск в названии файла (максимальный приоритет) ===
    for kw in keywords:
        if not kw:
            continue

        # Точное совпадение в названии файла
        if kw == filename_lower or kw == filename_lower.replace('.md', ''):
            total_score += 1000  # Максимальный балл
            matches.append(('filename_exact', kw, 0))
            best_position = 0
        elif kw in filename_lower:
            total_score += 500
            matches.append(('filename', kw, filename_lower.find(kw)))
            best_position = min(best_position, filename_lower.find(kw))
        elif kw in filename_lower.replace('.md', ''):
            total_score += 400
            matches.append(('filename_no_ext', kw, 0))
            best_position = 0
        
        # === 1.1 Поиск в названии папки (высокий приоритет) ===
        if folder_lower:
            if kw == folder_lower or kw in folder_lower:
                total_score += 300
                matches.append(('folder', kw, 0))
                best_position = 0
            if kw in folder_lower.replace(' ', ''):
                total_score += 200
                matches.append(('folder_no_space', kw, 0))

    # === 2. Поиск в заголовках (высокий приоритет) ===
    for i, title in enumerate(titles_lower):
        for kw in keywords:
            if not kw:
                continue
            if kw == title:
                total_score += 300
                matches.append(('title_exact', kw, i))
                best_position = 0
            elif kw in title:
                total_score += 150
                matches.append(('title', kw, i))
                best_position = 0

    # === 3. Поиск в содержимом документа ===
    doc_positions = defaultdict(list)
    for kw in keywords:
        if not kw or len(kw) < 2:
            continue

        start = 0
        while True:
            pos = doc_lower.find(kw, start)
            if pos == -1:
                break

            doc_positions[kw].append(pos)

            # Определяем контекст совпадения
            context_start = max(0, pos - 20)
            context = doc_lower[context_start:pos + len(kw) + 20]

            # Бонус за совпадение в начале документа
            if pos < 500:
                total_score += 50
                matches.append(('content_early', kw, pos))
            # Бонус за совпадение после заголовка
            elif '#' in context or '\n' in context:
                total_score += 30
                matches.append(('content_after_heading', kw, pos))
            else:
                total_score += 10
                matches.append(('content', kw, pos))

            best_position = min(best_position, pos)
            start = pos + 1

    # === 4. Бонус за количество уникальных ключевых слов ===
    matched_keywords = set(m[1] for m in matches)
    coverage = len(matched_keywords) / max(len(keywords), 1)
    total_score += int(coverage * 100)  # До 100 баллов за покрытие
    
    # === 5. Бонус за плотность ключевых слов ===
    if doc_text:
        keyword_density = len(matches) / (len(doc_text) / 1000)  # На 1000 символов
        if keyword_density > 5:
            total_score += 20
        elif keyword_density > 2:
            total_score += 10
    
    return {
        'score': total_score,
        'matches': matches,
        'best_position': best_position,
        'coverage': coverage
    }


def rebuild_file_metadata_cache():
    """Перестроить кэш метаданных файлов для быстрого поиска по названиям и заголовкам"""
    global file_metadata_cache, file_metadata_cache_dirty

    if not collection:
        return

    try:
        file_metadata_cache = {}

        # Получаем метаданные и документы для извлечения заголовков
        all_data = collection.get(include=["metadatas", "documents"])

        # Группируем по файлам и собираем статистику
        for i, meta in enumerate(all_data.get("metadatas", [])):
            source = meta.get("source", "")
            doc = all_data["documents"][i] if i < len(all_data.get("documents", [])) else ""

            if not source:
                continue

            if source not in file_metadata_cache:
                # Извлекаем путь папки
                source_path = Path(source)
                folder_path = str(source_path.parent) if source_path.parent else ""
                folder_name = source_path.parent.name.lower() if source_path.parent else ""
                
                file_metadata_cache[source] = {
                    "filename": source_path.name.lower() if source_path else "",
                    "filename_no_ext": "",
                    "chunk_count": 0,
                    "folder": meta.get("folder", ""),
                    "folder_name": folder_name,  # Имя папки для поиска
                    "folder_path": folder_path,  # Полный путь папки
                    "titles": [],  # Заголовки из документа
                    "full_content": "",  # Объединённое содержимое для поиска
                }
                # Извлекаем имя без расширения
                filename = file_metadata_cache[source]["filename"]
                if "." in filename:
                    file_metadata_cache[source]["filename_no_ext"] = filename.rsplit(".", 1)[0]
                else:
                    file_metadata_cache[source]["filename_no_ext"] = filename

            # Извлекаем заголовки и контент
            if doc:
                # Ищем заголовки markdown (# Заголовок)
                headings = re.findall(r'^#{1,3}\s+(.+)$', doc, re.MULTILINE | re.IGNORECASE)
                # Также берём первую строку как потенциальный заголовок
                first_line = doc.split('\n')[0].strip() if doc else ""
                if first_line and not first_line.startswith('#') and len(first_line) < 200:
                    file_metadata_cache[source]["titles"].append(first_line.lower())
                for h in headings:
                    file_metadata_cache[source]["titles"].append(h.lower())

                # Добавляем контент для поиска (ограничиваем размер)
                if len(file_metadata_cache[source]["full_content"]) < 50000:
                    file_metadata_cache[source]["full_content"] += " " + doc

            file_metadata_cache[source]["chunk_count"] += 1

        file_metadata_cache_dirty = False
        log(f"✓ File metadata cache rebuilt: {len(file_metadata_cache)} files")
    except Exception as e:
        log(f"✗ Rebuild file cache error: {e}", "ERROR")


def get_cached_file_metadata():
    """Получить актуальный кэш метаданных"""
    global file_metadata_cache_dirty
    
    if file_metadata_cache_dirty or not file_metadata_cache:
        rebuild_file_metadata_cache()
    
    return file_metadata_cache


# ============================================================================
# API ENDPOINTS - INDEXING
# ============================================================================


@app.get("/status", response_model=IndexingStatus)
async def get_indexing_status():
    """Get indexing status"""
    return indexing_status


@app.get("/search-files")
async def search_files(q: str):
    """
    WORLD'S BEST SEARCH - Умный, быстрый, релевантный поиск
    """
    if not collection:
        return {"exact_matches": [], "semantic_matches": []}

    query_lower = q.lower().strip()
    if not query_lower:
        return {"exact_matches": [], "semantic_matches": []}

    # === 1. ИЗВЛЕЧЕНИЕ КЛЮЧЕВЫХ СЛОВ ===
    keywords = extract_keywords(query_lower)
    expanded_keywords = expand_keywords_with_synonyms(keywords)

    log(f"🔍 Search: '{q}'")
    log(f"   Keywords (lemmatized): {keywords}")
    log(f"   Expanded (synonyms): {expanded_keywords[:15]}...")  # Показываем первые 15

    try:
        # === 2. БЫСТРЫЙ ПОИСК ПО КЭШУ (название + заголовки) ===
        file_metadata = get_cached_file_metadata()
        scored_files = []

        log(f"   Searching {len(file_metadata)} files in cache...")

        # Используем expanded_keywords для поиска
        for source, meta in file_metadata.items():
            # Считаем релевантность по названию и заголовкам
            result = calculate_relevance_score(
                doc_text=meta.get("full_content", ""),
                keywords=expanded_keywords,  # Используем расширенные ключевые слова
                filename=meta["filename"],
                titles=meta.get("titles", []),
                folder_name=meta.get("folder_name", "")  # Передаем имя папки
            )

            if result['score'] > 0:
                scored_files.append({
                    'source': source,
                    'score': result['score'],
                    'matches': result['matches'],
                    'best_position': result['best_position'],
                    'coverage': result['coverage'],
                    'match_type': 'metadata',
                    'filename': meta['filename'],
                    'titles': meta.get('titles', []),
                })

        # Сортируем по score
        scored_files.sort(key=lambda x: -x['score'])

        # Логируем топ-5 файлов
        if scored_files:
            log(f"   Top 5 files by score:")
            for f in scored_files[:5]:
                log(f"      • {f['filename']} (score: {f['score']}, matches: {len(f['matches'])})")

        # Если есть файлы с высоким score (>500) — возвращаем сразу (БЫСТРЫЙ ПУТЬ)
        high_relevance = [f for f in scored_files if f['score'] >= 500]
        if high_relevance:
            log(f"✓ Found {len(high_relevance)} high-relevance files (score >= 500) - returning fast")
            return {
                "exact_matches": [],
                "semantic_matches": [{
                    "source": f["source"],
                    "relevance": min(1.0, f["score"] / 1000),
                    "preview": "",
                    "match_type": f["match_type"],
                    "score": f["score"],
                    "filename": f["filename"]
                } for f in high_relevance[:20]]
            }

        # === 3. СЕМАНТИЧЕСКИЙ ПОИСК ЧЕРЕЗ ChromaDB ===
        log(f"   No high-relevance matches, using semantic search...")

        try:
            # Кэшируем эмбеддинг запроса
            query_embedding = embed_text(query_lower, use_cache=True)

            search_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=50,  # Берём больше для фильтрации
                include=["documents", "metadatas", "distances"]
            )

            # Обрабатываем и scored результаты
            semantic_scores = {}

            if search_results["documents"] and search_results["documents"][0]:
                for i, doc in enumerate(search_results["documents"][0]):
                    metadata = search_results["metadatas"][0][i] if search_results["metadatas"] else {}
                    distance = search_results["distances"][0][i] if search_results["distances"] else 0

                    source = metadata.get("source", "")
                    if not source:
                        continue

                    # === МЯГКИЙ ФИЛЬТР: проверяем наличие ключевых слов (оригинальных + синонимов) ===
                    doc_lower = doc.lower()
                    
                    # Проверяем и keywords, и expanded_keywords для лучшего покрытия
                    found_keywords = []
                    for kw in keywords:
                        if kw in doc_lower:
                            found_keywords.append(kw)
                    for kw in expanded_keywords:
                        if kw in doc_lower and kw not in found_keywords:
                            found_keywords.append(kw)

                    # Если вообще ничего не найдено — пропускаем
                    if not found_keywords:
                        continue

                    log(f"   ✓ {source.split('\\\\')[-1]}: found {len(found_keywords)} keywords, distance={distance:.3f}")

                    # Считаем умную релевантность
                    meta = file_metadata.get(source, {})
                    result = calculate_relevance_score(
                        doc_text=doc,
                        keywords=expanded_keywords,  # Используем расширенные ключевые слова
                        filename=meta.get("filename", ""),
                        titles=meta.get("titles", []),
                        folder_name=meta.get("folder_name", "")
                    )

                    # Комбинируем semantic score + keyword score
                    semantic_score = (1 - distance) * 200  # 0-200 от semantic
                    combined_score = result['score'] + semantic_score

                    # Извлекаем лучший preview
                    preview = ""
                    if result['best_position'] < len(doc):
                        start = max(0, result['best_position'] - 50)
                        end = min(len(doc), result['best_position'] + 150)
                        preview = "..." + doc[start:end] + "..." if start > 0 else doc[start:end]
                    else:
                        preview = doc[:200] if len(doc) > 200 else doc

                    if source not in semantic_scores or combined_score > semantic_scores[source]['score']:
                        semantic_scores[source] = {
                            'source': source,
                            'score': combined_score,
                            'distance': distance,
                            'keyword_score': result['score'],
                            'preview': preview,
                            'match_type': 'semantic',
                            'filename': meta.get("filename", ""),
                        }

            # Сортируем по combined score
            results = list(semantic_scores.values())
            results.sort(key=lambda x: -x['score'])

            # Снижаем порог с 100 до 50 для лучшего покрытия
            filtered_results = [r for r in results if r['score'] >= 50]

            if filtered_results:
                log(f"✓ Found {len(filtered_results)} semantic matches (score >= 50)")
            else:
                log(f"⚠ No semantic matches with score >= 50")

            return {
                "exact_matches": [],
                "semantic_matches": [{
                    "source": r["source"],
                    "relevance": min(1.0, r["score"] / 1000),
                    "preview": r["preview"],
                    "match_type": r["match_type"],
                    "score": r["score"],
                    "distance": r.get("distance", 0),
                    "filename": r.get("filename", "")
                } for r in filtered_results[:20]]
            }
            
        except Exception as e:
            log(f"✗ Semantic search error: {e}", "ERROR")
            return {"exact_matches": [], "semantic_matches": []}

    except Exception as e:
        log(f"✗ Search error: {e}", "ERROR")

    return {"exact_matches": [], "semantic_matches": []}


async def _fallback_keyword_search(keywords, query_lower):
    """Резервный поиск по ключевым словам, если семантический не сработал"""
    global file_metadata_cache

    if not collection:
        return {"exact_matches": [], "semantic_matches": []}

    try:
        # Получаем только метаданные — быстро
        file_metadata = get_cached_file_metadata()
        
        # Для каждого файла проверяем наличие ключевых слов
        matching_files = []
        for source, meta in file_metadata.items():
            # Проверяем название
            for kw in keywords:
                if kw in meta["filename"] or kw in meta["filename_no_ext"]:
                    matching_files.append({
                        "source": source,
                        "relevance": 0.8,
                        "preview": "",
                        "match_type": "name_fallback"
                    })
                    break
        
        return {
            "exact_matches": [],
            "semantic_matches": matching_files[:20]
        }
    except Exception as e:
        log(f"Fallback search error: {e}", "ERROR")
        return {"exact_matches": [], "semantic_matches": []}


@app.get("/file-content")
async def get_file_content(path: str):
    """Get content of a specific file"""
    if not collection:
        return {"content": "", "source": path}

    try:
        # Ищем все документы из этого файла
        import urllib.parse
        decoded_path = urllib.parse.unquote(path)

        # Используем filter для поиска по metadata
        results = collection.get(
            where={"source": decoded_path},
            include=["documents", "metadatas"]
        )

        if results["documents"] and len(results["documents"]) > 0:
            # Объединяем все chunks файла
            full_content = "\n\n".join(results["documents"])
            return {"content": full_content, "source": decoded_path}
        else:
            # Пробуем найти по частичному совпадению
            all_docs = collection.get(include=["documents", "metadatas"])
            file_docs = []
            for i, meta in enumerate(all_docs.get("metadatas", [])):
                if meta.get("source", "") == decoded_path:
                    file_docs.append(all_docs["documents"][i])

            if file_docs:
                return {"content": "\n\n".join(file_docs), "source": decoded_path}

        return {"content": "Файл не найден в базе", "source": decoded_path}
    except Exception as e:
        log(f"Get file content error: {e}", "ERROR")
        return {"content": f"Ошибка: {e}", "source": path}


@app.put("/file-content")
async def update_file_content(path: str, request: BaseModel):
    """Update content of a specific file"""
    import urllib.parse
    from pydantic import BaseModel as PydanticBaseModel
    
    class UpdateRequest(PydanticBaseModel):
        content: str
    
    try:
        decoded_path = urllib.parse.unquote(path)
        req = UpdateRequest(**request.dict())
        
        # Проверяем, существует ли файл
        file_path = Path(decoded_path)
        if not file_path.exists():
            raise HTTPException(status_code=404, detail="File not found")
        
        # Обновляем файл
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(req.content)
        
        log(f"File updated: {decoded_path}")
        
        # Перестраиваем кэш поиска
        global file_metadata_cache_dirty
        file_metadata_cache_dirty = True
        
        return {"success": True, "message": "File updated"}
    except HTTPException:
        raise
    except Exception as e:
        log(f"Update file content error: {e}", "ERROR")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/debug/db-info")
async def get_db_info():
    """Get database info for debugging"""
    if not collection:
        return {"error": "Collection not initialized"}
    
    count = collection.count()
    sample = collection.get(limit=5, include=["documents", "metadatas"])
    
    return {
        "total_documents": count,
        "sample_documents": [
            {"id": id, "source": meta.get("source", "unknown"), "preview": doc[:100] if doc else "empty"}
            for id, meta, doc in zip(sample["ids"], sample["metadatas"], sample["documents"])
        ] if sample["ids"] else []
    }


@app.get("/debug/search")
async def debug_search(query: str = "тест", n_results: int = 5):
    """Debug search endpoint"""
    if not collection:
        return {"error": "Collection not initialized"}
    
    try:
        query_embedding = embed_text(query)
    except Exception as e:
        return {"error": f"Embedding error: {e}"}
    
    try:
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"]
        )
        
        formatted_results = []
        if results["documents"] and results["documents"][0]:
            for i, doc in enumerate(results["documents"][0]):
                formatted_results.append({
                    "distance": results["distances"][0][i] if results["distances"] else None,
                    "source": results["metadatas"][0][i].get("source", "unknown") if results["metadatas"] else None,
                    "document_preview": doc[:200] if doc else "empty"
                })
        
        return {"query": query, "results": formatted_results}
    except Exception as e:
        return {"error": f"Search error: {e}"}


@app.get("/folders", response_model=FolderListResponse)
async def list_folders():
    """List all indexed folders"""
    folders = [FolderInfo(name=name, path=str(path), file_count=count_md_files(path)) for name, path in indexed_folders.items()]
    return FolderListResponse(folders=folders)


@app.post("/folders", response_model=FileOperationResponse)
async def add_folder_endpoint(request: AddFolderRequest):
    """Add folder for indexing"""
    try:
        add_folder(request.path, request.name)
        import threading
        thread = threading.Thread(
            target=lambda: process_markdown_files(Path(request.path), folder_name=request.name or request.path),
            daemon=True
        )
        thread.start()
        return FileOperationResponse(success=True, message=f"Folder added: {request.name or request.path}")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/folders/{folder_name}", response_model=FileOperationResponse)
async def remove_folder_endpoint(folder_name: str):
    """Remove folder from indexing"""
    if remove_folder(folder_name):
        if collection:
            results = collection.get(where={"folder": folder_name})
            if results["ids"]:
                collection.delete(ids=results["ids"])
        return FileOperationResponse(success=True, message=f"Folder removed: {folder_name}")
    raise HTTPException(status_code=404, detail="Folder not found")


@app.post("/folders/{folder_name}/reindex", response_model=FileOperationResponse)
async def reindex_folder_endpoint(folder_name: str):
    """Reindex folder"""
    if folder_name not in indexed_folders:
        raise HTTPException(status_code=404, detail="Folder not found")

    import threading
    thread = threading.Thread(
        target=lambda: process_markdown_files(indexed_folders[folder_name], force_reindex=True, folder_name=folder_name),
        daemon=True
    )
    thread.start()
    return FileOperationResponse(success=True, message=f"Reindexing started: {folder_name}")


@app.post("/index-new-files", response_model=FileOperationResponse)
async def index_new_files():
    """Index new or changed files in all folders"""
    global indexing_status
    
    if indexing_status["is_indexing"]:
        raise HTTPException(status_code=400, detail="Indexing already in progress")
    
    import threading
    thread = threading.Thread(target=run_indexing, daemon=True)
    thread.start()
    return FileOperationResponse(success=True, message="Indexing started")


# ============================================================================
# API ENDPOINTS - OLLAMA
# ============================================================================


@app.get("/ollama/status", response_model=OllamaStatus)
async def get_ollama_status():
    """Get Ollama status"""
    is_running = check_ollama_status()
    models = get_ollama_models() if is_running else []
    return OllamaStatus(is_running=is_running, models=models, host=OLLAMA_HOST, message="Running" if is_running else "Not running")


@app.get("/ollama/logs", response_model=OllamaLogsResponse)
async def get_ollama_logs():
    """Get Ollama logs"""
    is_running = check_ollama_status()
    logs = [OllamaLogEntry(**log) for log in ollama_logs[-50:]]
    return OllamaLogsResponse(logs=logs, is_running=is_running)


@app.post("/ollama/start", response_model=FileOperationResponse)
async def start_ollama_endpoint():
    """Start Ollama server"""
    if start_ollama_server():
        return FileOperationResponse(success=True, message="Ollama started")
    raise HTTPException(status_code=500, detail="Failed to start Ollama")


@app.post("/ollama/stop", response_model=FileOperationResponse)
async def stop_ollama_endpoint():
    """Stop Ollama server"""
    if stop_ollama_server():
        return FileOperationResponse(success=True, message="Ollama stopped")
    raise HTTPException(status_code=500, detail="Failed to stop Ollama")


@app.post("/ollama/restart", response_model=FileOperationResponse)
async def restart_ollama_endpoint():
    """Restart Ollama server"""
    stop_ollama_server()
    import time
    time.sleep(2)
    if start_ollama_server():
        return FileOperationResponse(success=True, message="Ollama restarted")
    raise HTTPException(status_code=500, detail="Failed to restart Ollama")


# ============================================================================
# API ENDPOINTS - FILE OPERATIONS
# ============================================================================


@app.post("/upload-vault", response_model=FileOperationResponse)
async def upload_vault(files: List[UploadFile] = File(...)):
    """Upload markdown files"""
    uploaded_count = 0
    for file in files:
        if file.filename.endswith(".md"):
            file_path = UPLOADED_FILES_PATH / file.filename
            with open(file_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            uploaded_count += 1

    if uploaded_count > 0:
        import threading
        thread = threading.Thread(target=lambda: process_markdown_files(UPLOADED_FILES_PATH, folder_name="uploaded"), daemon=True)
        thread.start()

    return FileOperationResponse(success=True, message=f"Uploaded {uploaded_count} files")


@app.post("/upload-zip", response_model=FileOperationResponse)
async def upload_zip_archive(file: UploadFile = File(...)):
    """Upload and extract ZIP archive"""
    if not file.filename.endswith(".zip"):
        raise HTTPException(status_code=400, detail="Must be a ZIP file")

    import uuid
    temp_dir = UPLOADED_FILES_PATH / f"temp_{uuid.uuid4().hex}"
    temp_dir.mkdir(exist_ok=True)

    try:
        zip_path = temp_dir / file.filename
        with open(zip_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)

        md_count = 0
        for md_file in temp_dir.rglob("*.md"):
            relative_path = md_file.relative_to(temp_dir)
            dest_path = UPLOADED_FILES_PATH / relative_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(md_file, dest_path)
            md_count += 1

        shutil.rmtree(temp_dir)

        if md_count > 0:
            import threading
            thread = threading.Thread(target=lambda: process_markdown_files(UPLOADED_FILES_PATH), daemon=True)
            thread.start()

        return FileOperationResponse(success=True, message=f"Extracted {md_count} files")

    except zipfile.BadZipFile:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Invalid ZIP file")
    except Exception as e:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/files", response_model=FileListResponse)
async def list_files():
    """List all uploaded files"""
    files = []
    if UPLOADED_FILES_PATH.exists():
        for file_path in UPLOADED_FILES_PATH.rglob("*.md"):
            stat = file_path.stat()
            files.append(FileInfo(filename=file_path.name, path=str(file_path.relative_to(UPLOADED_FILES_PATH)), size=stat.st_size, modified=stat.st_mtime))
    return FileListResponse(files=files)


@app.delete("/files/{file_path:path}", response_model=FileOperationResponse)
async def delete_file(file_path: str):
    """Delete file"""
    full_path = UPLOADED_FILES_PATH / file_path
    if not full_path.exists():
        raise HTTPException(status_code=404, detail="File not found")
    full_path.unlink()
    file_id = str(full_path)
    if file_id in processed_files_cache:
        del processed_files_cache[file_id]
        save_cache()
    if collection:
        results = collection.get(where={"source": str(full_path)})
        if results["ids"]:
            collection.delete(ids=results["ids"])
    return FileOperationResponse(success=True, message=f"Deleted: {file_path}")


# ============================================================================
# API ENDPOINTS - QUERY & GENERATE
# ============================================================================


def get_chat_response(messages: list) -> str:
    """Get response from Ollama"""
    client = ollama.Client(host=OLLAMA_HOST)
    response = client.chat(model=OLLAMA_MODEL, messages=messages)
    return response["message"]["content"]


async def search_internet(query: str):
    """Search internet via DuckDuckGo"""
    results = []
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("https://html.duckduckgo.com/html/", params={"q": query}, headers={"User-Agent": "Mozilla/5.0"})
            from html.parser import HTMLParser

            class DuckDuckGoParser(HTMLParser):
                def __init__(self):
                    super().__init__()
                    self.results = []
                    self.in_title = False
                    self.current_result = {}

                def handle_starttag(self, tag, attrs):
                    attrs_dict = dict(attrs)
                    if tag == "a" and "result" in attrs_dict.get("class", ""):
                        self.in_title = True
                        self.current_result["url"] = attrs_dict.get("href", "")

                def handle_endtag(self, tag):
                    if tag == "a" and self.in_title:
                        if "title" in self.current_result:
                            self.results.append(self.current_result)
                        self.current_result = {}
                        self.in_title = False

                def handle_data(self, data):
                    if self.in_title:
                        self.current_result["title"] = data.strip()

            parser = DuckDuckGoParser()
            parser.feed(response.text)

            for result in self.results[:5]:
                results.append({"title": result.get("title", ""), "url": result.get("url", ""), "snippet": ""})

    except Exception as e:
        log(f"Internet search error: {e}", "ERROR")

    return results


@app.post("/query", response_model=QueryResponse)
async def query_knowledge_base(request: QueryRequest):
    """Query the knowledge base with LLM-generated answer"""

    query = request.query.strip()
    
    # Проверяем, есть ли указание на конкретный файл (формат "path: question")
    target_file = None
    actual_query = query
    if ": " in query:
        parts = query.split(": ", 1)
        target_file = parts[0].strip()
        actual_query = parts[1].strip() if len(parts) > 1 else query
    
    log(f"Query: {actual_query}, Target file: {target_file}")

    # Шаг 1: Семантический поиск через ChromaDB
    try:
        query_embedding = embed_text(actual_query)
    except Exception as e:
        log(f"Embedding error: {e}", "ERROR")
        return QueryResponse(answer=f"Ошибка создания эмбеддинга: {e}", sources=[], used_internet=False)

    try:
        # Если указан конкретный файл — фильтруем по нему
        if target_file:
            # Пробуем найти файл по частичному совпадению
            all_metadata = collection.get(include=["metadatas"])
            matched_source = None
            
            for meta in all_metadata.get("metadatas", []):
                source = meta.get("source", "")
                # Ищем точное совпадение или совпадение по имени файла
                if source == target_file or source.endswith(target_file) or target_file.endswith(source):
                    matched_source = source
                    break
            
            if matched_source:
                log(f"Found matched source: {matched_source}")
                search_results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=request.n_results * 2,
                    where={"source": matched_source},  # Фильтр по файлу
                    include=["documents", "metadatas", "distances"]
                )
            else:
                log(f"No exact match found, searching all files")
                # Если не нашли точное совпадение — ищем по всем файлам
                search_results = collection.query(
                    query_embeddings=[query_embedding],
                    n_results=request.n_results * 2,
                    include=["documents", "metadatas", "distances"]
                )
        else:
            search_results = collection.query(
                query_embeddings=[query_embedding],
                n_results=request.n_results * 2,
                include=["documents", "metadatas", "distances"]
            )
    except Exception as e:
        log(f"Search error: {e}", "ERROR")
        return QueryResponse(answer=f"Ошибка поиска в базе: {e}", sources=[], used_internet=False)

    sources = []
    context_parts = []

    if search_results["documents"] and search_results["documents"][0]:
        for i, doc in enumerate(search_results["documents"][0]):
            metadata = search_results["metadatas"][0][i] if search_results["metadatas"] else {}
            distance = search_results["distances"][0][i] if search_results["distances"] else 0

            # Берём документы с distance < 0.75 (более релевантные)
            if distance < 0.75:
                context_parts.append(doc)
                sources.append({
                    "source": metadata.get("source", "Unknown"),
                    "relevance": round(1 - distance / 2, 2),
                    "distance": round(distance, 3)
                })
    
    log(f"Found {len(context_parts)} relevant chunks for query: {actual_query[:50]}")

    # Если ничего не найдено — возвращаем ответ без нейросети
    if not context_parts:
        return QueryResponse(
            answer="По вашему запросу ничего не найдено в базе знаний.\n\nПроверьте:\n• Правильность написания названия\n• Наличие соответствующих документов в базе\n• Попробуйте другой формулировкой",
            sources=[],
            used_internet=False
        )

    # Шаг 2: Генерируем ответ через LLM на основе найденного контекста
    context_text = "\n\n---\n\n".join(context_parts[:5])  # Берём до 5 наиболее релевантных чанков
    
    system_prompt = """Ты — умный ассистент для работы с базой знаний. Твоя задача — дать ТОЧНЫЙ и УМЕСТНЫЙ ответ на вопрос пользователя.

КРИТИЧЕСКИ ВАЖНЫЕ ПРАВИЛА:
1. ⚡ ГЛАВНОЕ ПРАВИЛО: Будь КРАТКИМ! Не добавляй лишнюю информацию.
2. ✅ Если вопрос простой (факт, число, имя, пароль) — дай ТОЛЬКО ответ без объяснений.
3. ✅ Если вопрос сложный (объяснение, инструкция) — дай развёрнутый ответ.
4. ✅ НЕ копируй текст из контекста дословно — пересказывай своими словами.
5. ✅ НЕ добавляй вступления типа "Из контекста я понимаю...", "В предоставленной информации...".
6. ✅ НЕ добавляй заключения типа "Если вам нужна ещё информация...", "Надеюсь это поможет...".
7. ✅ Отвечай на РУССКОМ языке.
8. ✅ Если в контексте нет ответа — честно скажи об этом ОДНИМ предложением.

ПРИМЕРЫ ПРАВИЛЬНЫХ ОТВЕТОВ:
Вопрос: "Какой у меня логин?"
✅ Правильно: "Ваш логин: MaximVill"
❌ Неправильно: "Из контекста я вижу, что вы спрашиваете про логин. Ваш логин: MaximVill. Вы пользовались нашим ресурсом..."

Вопрос: "Какой пароль?"
✅ Правильно: "Ваш пароль: 0231658890"
❌ Неправильно: "Ваш пароль: 0231658890. Пароль представляет собой набор символов для входа в систему..."

Вопрос: "Как установить Docker?"
✅ Правильно: Развёрнутая инструкция с шагами (т.к. вопрос сложный)

Формат ответа:
- Для простых фактов: ТОЛЬКО факт (1-2 предложения)
- Для сложных вопросов: структурированный ответ с шагами
- Используй Markdown-разметку (жирный текст, списки, код)"""

    # Определяем тип вопроса (простой или сложный)
    simple_question_keywords = [
        'какой', 'какая', 'какое', 'какие',  # вопросы о фактах
        'сколько', 'где', 'куда', 'откуда',  # вопросы о месте/количестве
        'кто', 'что', 'чей',  # вопросы о принадлежности
        'логин', 'пароль', 'email', 'почта', 'имя', 'фамилия',  # конкретные данные
        'номер', 'адрес', 'порт', 'url', 'ссылка',  # технические данные
    ]
    
    is_simple_question = any(kw in actual_query.lower() for kw in simple_question_keywords)
    
    if is_simple_question:
        system_prompt += "\n\n⚡ СЕЙЧАС У ТЕБЯ ПРОСТОЙ ВОПРОС — ДАЙ МАКСИМАЛЬНО КРАТКИЙ ОТВЕТ (1-2 предложения)!"

    user_prompt = f"""КОНТЕКСТ ИЗ БАЗЫ ЗНАНИЙ:
{context_text}

ВОПРОС ПОЛЬЗОВАТЕЛЯ:
{actual_query}

ТВОЙ ОТВЕТ (без вступлений и заключений, только суть):"""

    try:
        client = ollama.Client(host=OLLAMA_HOST)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        log(f"Calling Ollama with {len(user_prompt)} chars prompt...")
        
        import time
        start_time = time.time()
        response = client.chat(model=OLLAMA_MODEL, messages=messages)
        elapsed_time = time.time() - start_time
        
        llm_answer = response["message"]["content"]

        log(f"✓ LLM answer generated: {len(llm_answer)} chars in {elapsed_time:.2f}s")
        log(f"Answer preview: {llm_answer[:200]}...")

        return QueryResponse(
            answer=llm_answer,
            sources=sources[:request.n_results],  # Возвращаем топ источников
            used_internet=False
        )
    except Exception as e:
        log(f"✗ LLM generation error: {e}", "ERROR")
        # Fallback: возвращаем найденные чанки
        answer_parts = []
        for i, doc in enumerate(context_parts[:3]):
            source_name = sources[i]["source"].split("\\")[-1] if i < len(sources) else "Unknown"
            answer_parts.append(f"**Из источника \"{source_name}\":**\n{doc}")

        return QueryResponse(
            answer="\n\n".join(answer_parts),
            sources=sources[:request.n_results],
            used_internet=False
        )


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    """Generate text without knowledge base"""
    messages = []
    if request.system_prompt:
        messages.append({"role": "system", "content": request.system_prompt})
    messages.append({"role": "user", "content": request.prompt})

    try:
        client = ollama.Client(host=OLLAMA_HOST)
        response = client.chat(model=OLLAMA_MODEL, messages=messages)
        return GenerateResponse(text=response["message"]["content"], model=OLLAMA_MODEL)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================================
# FRONTEND
# ============================================================================


@app.get("/", response_class=HTMLResponse)
async def get_frontend():
    """Serve frontend"""
    html_path = BASE_DIR / "static" / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found")
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


static_path = BASE_DIR / "static"
static_path.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_path)), name="static")


# ============================================================================
# MAIN
# ============================================================================


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Knowledge Base AI")
    parser.add_argument("--reset", action="store_true", help="Reset database")
    parser.add_argument("--reindex", action="store_true", help="Reindex all files")
    parser.add_argument("--port", type=int, default=8087, help="Server port")
    return parser.parse_args()


if __name__ == "__main__":
    import uvicorn

    args = parse_args()

    if args.reset:
        INIT_MODE = "reset"
    elif args.reindex:
        INIT_MODE = "reindex"

    uvicorn.run(app, host="0.0.0.0", port=args.port)
