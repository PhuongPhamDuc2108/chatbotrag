import os
import json
import uuid
import logging
from datetime import datetime
from typing import List, Dict, Optional
from urllib.parse import unquote
import re
# Load biến môi trường
from dotenv import load_dotenv

load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env'))

import fitz  # PyMuPDF
import numpy as np
from flask import Flask, request, jsonify, send_file
from flask_cors import CORS
# Lưu ý: Không dùng secure_filename cho tên file tiếng Việt để hiển thị, chỉ dùng để lưu an toàn
from werkzeug.utils import secure_filename
import google.generativeai as genai
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --- CẤU HÌNH SERVER ---
app = Flask(__name__)

# Cho phép mọi nguồn truy cập (Fix triệt để CORS)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    print("⚠️ CẢNH BÁO: Chưa tìm thấy GOOGLE_API_KEY trong file .env")

UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
DB_FILE = os.path.join(BASE_DIR, "chatbot_memory.json")
IMAGE_MANIFEST_PATH = os.path.join(BASE_DIR, "image_data.json")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


class PDFChatbot:
    def __init__(self):
        self.image_manifest = self._load_image_manifest(IMAGE_MANIFEST_PATH)
        self.setup_models()

        # [THAY ĐỔI 1] Cấu hình Chunk siêu nhỏ để bắt chi tiết
        self.chunk_size = 250  # Giảm xuống 250 để tách từng ý nhỏ
        self.chunk_overlap = 50  # Overlap nhỏ để giữ mạch nhưng không trùng lặp nhiều

        self.min_sim_answer = 0.30  # Giảm nhẹ ngưỡng sim vì chunk nhỏ vector có thể biến động hơn

        self.documents: List[str] = []
        self.document_metadata: List[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.processed_files: Dict[str, List[str]] = {}

        if not self.load_db():
            self.clear_memory(save_after_clear=False)

    def _load_image_manifest(self, json_path: str) -> Dict[int, str]:
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return {int(item['page']): item['path'] for item in data}
        except Exception:
            return {}

    def setup_models(self):
        if GOOGLE_API_KEY:
            genai.configure(api_key=GOOGLE_API_KEY)
            self.llm = genai.GenerativeModel('gemini-2.0-flash')
        self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        logger.info("✅ Models loaded successfully.")

    def save_db(self):
        try:
            chunk_list = []
            if self.documents and self.embeddings is not None:
                for i, doc in enumerate(self.documents):
                    meta = self.document_metadata[i].copy()
                    if 'datetime_obj' in meta and isinstance(meta['datetime_obj'], datetime):
                        meta['datetime_obj'] = meta['datetime_obj'].isoformat()

                    chunk_obj = {
                        "text": doc,
                        "metadata": meta,
                        "embedding": self.embeddings[i].tolist()
                    }
                    chunk_list.append(chunk_obj)

            final_data = {
                "chunks": chunk_list,
                "processed_files": self.processed_files
            }
            with open(DB_FILE, 'w', encoding='utf-8') as f:
                json.dump(final_data, f, ensure_ascii=False, indent=2)
            logger.info("💾 Database saved.")
        except Exception as e:
            logger.error(f"Save DB Error: {e}")

    def load_db(self) -> bool:
        if not os.path.exists(DB_FILE): return False
        try:
            with open(DB_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
            loaded_chunks = data.get("chunks", [])
            self.processed_files = data.get("processed_files", {})

            if not loaded_chunks: return False

            self.documents = []
            self.document_metadata = []
            emb_list = []

            for item in loaded_chunks:
                self.documents.append(item["text"])
                meta = item["metadata"]
                if 'datetime_obj' in meta and meta['datetime_obj']:
                    try:
                        meta['datetime_obj'] = datetime.fromisoformat(meta['datetime_obj'])
                    except:
                        meta['datetime_obj'] = datetime.now()
                else:
                    meta['datetime_obj'] = datetime.now()
                self.document_metadata.append(meta)
                emb_list.append(item["embedding"])

            if emb_list:
                self.embeddings = np.array(emb_list, dtype=np.float32)
            else:
                self.embeddings = None
            logger.info(f"📂 Loaded {len(self.documents)} chunks from DB.")
            return True
        except Exception:
            return False

    def clear_memory(self, save_after_clear=True):
        self.documents = []
        self.embeddings = None
        self.document_metadata = []
        self.processed_files = {}
        if save_after_clear and os.path.exists(DB_FILE):
            try:
                os.remove(DB_FILE)
            except:
                pass

    # [THAY ĐỔI 2] Cải thiện thuật toán cắt câu để xử lý tốt hơn các dòng ngắn/list
    def split_text_into_chunks(self, text: str, max_size: int, overlap: int) -> List[str]:
        if not text: return []
        text = re.sub(r'\s+', ' ', text).strip()

        # Tách câu dựa trên dấu chấm câu (.?!) HOẶC ký tự xuống dòng (\n)
        # Điều này giúp các gạch đầu dòng (bullet points) được tách riêng dù không có dấu chấm
        sentences = re.split(r'(?<=[.?!])\s+|\n+', text)

        chunks = []
        current_chunk = []
        current_len = 0

        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence: continue

            s_len = len(sentence)

            # Nếu 1 câu quá dài (dài hơn cả max_size), buộc phải cắt thô
            if s_len > max_size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []
                    current_len = 0
                for i in range(0, s_len, max_size - overlap):
                    chunks.append(sentence[i: i + max_size])
                continue

            # Nếu cộng thêm câu này mà vượt quá max_size thì chốt chunk cũ
            if current_len + s_len + 1 > max_size:
                chunks.append(" ".join(current_chunk))
                # Logic overlap: giữ lại các câu cuối của chunk trước để làm ngữ cảnh cho chunk sau
                overlap_len = 0
                new_chunk = []
                for s in reversed(current_chunk):
                    if overlap_len + len(s) < overlap:
                        new_chunk.insert(0, s)
                        overlap_len += len(s)
                    else:
                        break
                current_chunk = new_chunk + [sentence]
                current_len = sum(len(s) for s in current_chunk) + len(current_chunk)
            else:
                current_chunk.append(sentence)
                current_len += s_len + 1

        if current_chunk: chunks.append(" ".join(current_chunk))
        return chunks

    def powerful_chunking_strategy(self, text: str) -> List[Dict]:
        heading_pattern = r'^(\s*(?:Phần|Chương|Điều|Mục|Bài)\s+\d+.*|\s*[IVX]+\.\s+.*|\s*[a-z]\)\s+.*|\s*[A-ZÀ-Ỹ\s]{5,50}$)'
        try:
            splits = re.split(heading_pattern, text, flags=re.MULTILINE)
        except re.error:
            return [{"heading": "Nội dung", "content": text}]

        all_final_chunks = []
        current_heading = "Tổng quan"

        for i in range(len(splits)):
            segment = splits[i].strip()
            if not segment: continue
            if re.match(heading_pattern, segment, flags=re.MULTILINE):
                current_heading = re.sub(r'\s+', ' ', segment).strip()
            else:
                sub_chunks = self.split_text_into_chunks(segment, self.chunk_size, self.chunk_overlap)
                for sub in sub_chunks:
                    if sub.strip():
                        all_final_chunks.append({"heading": current_heading, "content": sub.strip()})
        return all_final_chunks

    def process_pdf(self, file_path_on_disk: str, original_filename: str) -> str:
        try:
            current_time = datetime.now()
            timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")

            logger.info(f"Processing PDF: {file_path_on_disk}")
            doc = fitz.open(file_path_on_disk)
            new_docs = []
            new_metas = []

            for page_num in range(len(doc)):
                try:
                    page = doc.load_page(page_num)
                    text = page.get_text("text")
                except:
                    continue
                if not text.strip(): continue

                chunks = self.powerful_chunking_strategy(text)
                img_path = self.image_manifest.get(page_num + 1)

                for chunk in chunks:
                    full_text = f"Tiêu đề: {chunk['heading']}\nNội dung: {chunk['content']}"
                    new_docs.append(full_text)
                    new_metas.append({
                        'id': str(uuid.uuid4()),
                        'source_file': original_filename,
                        'page_number': page_num + 1,
                        'image_path': img_path,
                        'heading': chunk['heading'],
                        'timestamp': timestamp_str,
                        'datetime_obj': current_time
                    })
            doc.close()

            if not new_docs: return "File PDF không có nội dung text (có thể là ảnh scan)."

            new_embs = self.embedding_model.encode(new_docs, show_progress_bar=False)
            self.documents.extend(new_docs)
            self.document_metadata.extend(new_metas)
            self.embeddings = new_embs if self.embeddings is None else np.vstack([self.embeddings, new_embs])

            if original_filename not in self.processed_files: self.processed_files[original_filename] = []
            self.processed_files[original_filename].append(timestamp_str)
            self.save_db()
            return f"Đã xử lý thành công '{original_filename}'."
        except Exception as e:
            logger.error(f"PDF Error: {e}")
            return f"Lỗi xử lý PDF: {str(e)}"

    def manual_update(self, heading: str, content: str) -> str:
        current_time = datetime.now()
        timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
        sub_chunks = self.split_text_into_chunks(content, self.chunk_size, self.chunk_overlap)

        new_docs = []
        new_metas = []
        for sub_c in sub_chunks:
            full_text = f"Tiêu đề: {heading}\nNội dung: {sub_c}"
            new_docs.append(full_text)
            new_metas.append({
                'id': str(uuid.uuid4()),
                'source_file': "Cập nhật thủ công",
                'page_number': "N/A",
                'image_path': None,
                'heading': heading,
                'timestamp': timestamp_str,
                'datetime_obj': current_time
            })

        if not new_docs: return "Nội dung trống."

        new_embs = self.embedding_model.encode(new_docs, show_progress_bar=False)
        self.documents.extend(new_docs)
        self.document_metadata.extend(new_metas)
        self.embeddings = new_embs if self.embeddings is None else np.vstack([self.embeddings, new_embs])

        if "Cập nhật thủ công" not in self.processed_files: self.processed_files["Cập nhật thủ công"] = []
        self.processed_files["Cập nhật thủ công"].append(f"{heading} ({timestamp_str})")
        self.save_db()
        return f"Đã thêm kiến thức: {heading}"

    def search_relevant_documents(self, query: str, top_k: int = 5):
        if self.embeddings is None: return []
        q_emb = self.embedding_model.encode([query])
        sims = cosine_similarity(q_emb, self.embeddings)[0]

        candidates = []

        for i in range(len(sims)):
            s = float(sims[i])
            if s < self.min_sim_answer: continue

            meta = self.document_metadata[i]

            bonus = 0.0
            if meta.get('source_file') == "Cập nhật thủ công":
                bonus = 0.15

            final_score = s + bonus

            candidates.append({
                "index": i,
                "score": final_score,
                "original_sim": s,
                "metadata": meta,
                "text": self.documents[i]
            })

        candidates.sort(key=lambda x: (x["score"], x["metadata"].get("datetime_obj", datetime.min).timestamp()),
                        reverse=True)

        result = []
        for item in candidates[:top_k]:
            result.append((item["text"], item["original_sim"], item["metadata"]))

        return result

    def generate_answer(self, query: str):
        if not self.documents:
            return "Chưa có dữ liệu. Vui lòng tải file PDF lên.", [], []

        relevant = self.search_relevant_documents(query, top_k=5)
        if not relevant:
            return "Không tìm thấy thông tin phù hợp.", [], []

        context_parts = []
        debug_info = []
        relevant_page_images = {}

        for idx, (doc, sim, meta) in enumerate(relevant, 1):
            page = meta.get('page_number')
            heading = meta.get('heading')
            img_path = meta.get('image_path')
            src_file = meta.get('source_file')

            source_display = f"Trang {page}" if page != "N/A" else "Dữ liệu thủ công"

            if page != "N/A" and img_path:
                relevant_page_images[int(page)] = img_path

            debug_info.append({
                "heading": heading,
                "score": sim,
                "source": src_file,
                "page": page,
                "content": doc.replace(f"Tiêu đề: {heading}\nNội dung:", "").strip()
            })

            priority_tag = "[ƯU TIÊN - MỚI NHẤT]" if idx == 1 else ""
            context_parts.append(f"--- Trích dẫn {idx} {priority_tag} ({source_display}) ---\n{doc}")

        prompt = f"""
                Bạn là trợ lý AI chuyên nghiệp.
                Dựa vào DỮ LIỆU dưới đây để trả lời câu hỏi.

                DỮ LIỆU ĐẦU VÀO:
                {chr(10).join(context_parts)}

                CÂU HỎI: "{query}"

                YÊU CẦU TRẢ LỜI:
                1. Trả lời CỰC KỲ CHI TIẾT và ĐẦY ĐỦ. Tuyệt đối KHÔNG trả lời cộc lốc hay tóm tắt sơ sài.
                2. Nếu câu hỏi về quy định, thang điểm, tiêu chuẩn: Hãy LIỆT KÊ đầy đủ các mục, con số, điều kiện ra (dùng gạch đầu dòng).
                3. Nếu có thông tin mâu thuẫn, ưu tiên thông tin [ƯU TIÊN - MỚI NHẤT].
                4. Ghi rõ nguồn trích dẫn ở cuối đoạn văn (Ví dụ: Theo trang X).
                5. QUAN TRỌNG: Ở dòng cuối cùng của câu trả lời, HÃY LIỆT KÊ danh sách các số trang (chỉ lấy số) mà bạn thực sự dùng thông tin của trang đó để trả lời, theo định dạng: PAGES: [trang_1, trang_2]. 
                   Ví dụ: PAGES: [5, 12]. Nếu không có số trang (ví dụ dữ liệu thủ công), ghi: PAGES: [].
                """

        try:
            if not GOOGLE_API_KEY: return "Lỗi API Key.", [], []
            resp = self.llm.generate_content(prompt)
            raw_answer = resp.text
        except Exception as e:
            raw_answer = f"Lỗi LLM: {str(e)}"

        # Xử lý lấy ảnh theo danh sách trang
        images = []
        final_answer = raw_answer
        used_pages = []

        match = re.search(r'PAGES:\s*\[(.*?)\]', raw_answer, re.DOTALL)
        if match:
            page_content = match.group(1)
            try:
                if page_content.strip():
                    used_pages = [int(p.strip()) for p in page_content.split(',') if p.strip().isdigit()]
            except Exception:
                pass
            final_answer = raw_answer.replace(match.group(0), "").strip()

        seen_imgs = set()
        if used_pages:
            for p in used_pages:
                if p in relevant_page_images:
                    full_img_path = os.path.join(BASE_DIR, relevant_page_images[p])
                    if full_img_path not in seen_imgs and os.path.exists(full_img_path):
                        images.append({
                            "path": relevant_page_images[p],
                            "caption": f"Minh họa Trang {p}"
                        })
                        seen_imgs.add(full_img_path)

        return final_answer, images, debug_info


bot = PDFChatbot()


@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files: return jsonify({"error": "No file"}), 400
    file = request.files['file']
    if file.filename == '': return jsonify({"error": "No filename"}), 400

    # Lưu file với tên an toàn
    original_filename = file.filename
    file_ext = os.path.splitext(original_filename)[1]
    safe_filename = f"{uuid.uuid4()}{file_ext}"
    save_path = os.path.join(UPLOAD_FOLDER, safe_filename)

    try:
        file.save(save_path)
        msg = bot.process_pdf(save_path, original_filename)
        return jsonify({"message": msg, "files": bot.processed_files})
    except Exception as e:
        return jsonify({"error": f"Upload failed: {str(e)}"}), 500


@app.route('/api/manual_update', methods=['POST', 'OPTIONS'])
def manual_update():
    if request.method == 'OPTIONS': return jsonify({}), 200
    try:
        data = request.json
        msg = bot.manual_update(data.get('heading'), data.get('content'))
        return jsonify({"message": msg, "files": bot.processed_files})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route('/api/chat', methods=['POST'])
def chat():
    data = request.json
    answer, images, debug = bot.generate_answer(data.get('query'))
    processed_imgs = []
    for img in images:
        processed_imgs.append({
            "url": f"/api/image?path={img['path']}",
            "path": img['path'],
            "caption": img['caption']
        })
    return jsonify({"answer": answer, "images": processed_imgs, "debug": debug})


@app.route('/api/history', methods=['GET'])
def get_history(): return jsonify(bot.processed_files)


@app.route('/api/clear', methods=['POST'])
def clear_memory():
    bot.clear_memory()
    return jsonify({"message": "Memory cleared"})


@app.route('/api/image', methods=['GET'])
def get_image():
    img_path = request.args.get('path')
    if not img_path: return "Missing path", 400
    decoded_path = unquote(img_path)
    full_path = os.path.join(BASE_DIR, decoded_path)
    if os.path.exists(full_path): return send_file(full_path)
    return "Image not found", 404


if __name__ == '__main__':
    app.run(debug=True, port=5000)