import os
import re
import gradio as gr
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import google.generativeai as genai
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path
import fitz  # PyMuPDF
import json
from datetime import datetime
import uuid

# Cấu hình logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Tên file lưu trữ bộ nhớ
DB_FILE = "chatbot_memory.json"

class PDFChatbot:
    def __init__(self, google_api_key: str, image_manifest_path: str):
        self.google_api_key = google_api_key
        self.image_manifest = self._load_image_manifest(image_manifest_path)
        self.setup_models()
        
        # --- CẤU HÌNH CHUNKING & SEARCH ---
        self.chunk_size = 800          # Kích thước chunk mục tiêu
        self.chunk_overlap = 150       # Kích thước gối đầu
        self.min_sim_answer = 0.45     
        self.min_sim_related = 0.40    
        self.sim_tolerance = 0.05      

        # Bộ nhớ runtime
        self.documents: List[str] = []
        self.document_metadata: List[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.processed_files: Dict[str, List[str]] = {}

        # Tự động tải DB khi khởi động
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
        genai.configure(api_key=self.google_api_key)
        self.llm = genai.GenerativeModel('gemini-2.0-flash')
        self.embedding_model = SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')
        logger.info("Đã khởi tạo models.")

    # --- LƯU TRỮ THEO CHUNK OBJECT ---
    def save_db(self):
        """Lưu từng chunk kèm metadata và vector của nó vào JSON"""
        try:
            chunk_list = []
            
            # Kiểm tra nếu có dữ liệu để lưu
            if self.documents and self.embeddings is not None and len(self.documents) == len(self.embeddings):
                for i, doc in enumerate(self.documents):
                    # Xử lý metadata (datetime -> string)
                    meta = self.document_metadata[i].copy()
                    if 'datetime_obj' in meta and isinstance(meta['datetime_obj'], datetime):
                        meta['datetime_obj'] = meta['datetime_obj'].isoformat()
                    
                    # Tạo object chunk
                    chunk_obj = {
                        "text": doc,
                        "metadata": meta,
                        "embedding": self.embeddings[i].tolist() # Numpy -> List
                    }
                    chunk_list.append(chunk_obj)

            final_data = {
                "chunks": chunk_list,
                "processed_files": self.processed_files
            }

            with open(DB_FILE, 'w', encoding='utf-8') as f:
                json.dump(final_data, f, ensure_ascii=False, indent=2)
            
            logger.info(f"Đã lưu {len(chunk_list)} chunks vào DB.")
        except Exception as e:
            logger.error(f"Lỗi save DB: {e}")

    def load_db(self) -> bool:
        """Load lại data và bung ra các biến runtime"""
        if not os.path.exists(DB_FILE): return False
        try:
            logger.info("Đang tải dữ liệu từ file JSON...")
            with open(DB_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)

            loaded_chunks = data.get("chunks", [])
            self.processed_files = data.get("processed_files", {})
            
            if not loaded_chunks:
                logger.warning("File JSON rỗng hoặc không có chunks.")
                return False

            # Reset runtime memory
            self.documents = []
            self.document_metadata = []
            emb_list = []

            # Bung nén từng chunk
            for item in loaded_chunks:
                self.documents.append(item["text"])
                
                # Restore metadata
                meta = item["metadata"]
                if 'datetime_obj' in meta and meta['datetime_obj']:
                    try:
                        meta['datetime_obj'] = datetime.fromisoformat(meta['datetime_obj'])
                    except:
                        meta['datetime_obj'] = datetime.now()
                else:
                    meta['datetime_obj'] = datetime.now()
                self.document_metadata.append(meta)
                
                # Restore embedding
                emb_list.append(item["embedding"])

            # Chuyển embedding list -> numpy array
            if emb_list:
                self.embeddings = np.array(emb_list, dtype=np.float32)
            else:
                self.embeddings = None
            
            logger.info(f"Load thành công {len(self.documents)} chunks.")
            return True
        except Exception as e:
            logger.error(f"Lỗi load DB: {e}")
            return False

    def clear_memory(self, save_after_clear=True):
        self.documents = []
        self.embeddings = None
        self.document_metadata = []
        self.processed_files = {}
        if save_after_clear and os.path.exists(DB_FILE):
            try:
                os.remove(DB_FILE)
            except: pass
        return [], "", "Đã xóa sạch bộ nhớ.", "Chưa có tài liệu.", None, None

    # --- CHUNKING LOGIC (FIXED REGEX ERROR) ---
    def clean_text(self, text: str) -> str:
        text = re.sub(r'\s+', ' ', text)
        return text.strip()

    def split_text_into_chunks(self, text: str, max_size: int, overlap: int) -> List[str]:
        if not text: return []
        sentences = re.split(r'(?<=[.?!])\s+', text)
        chunks = []
        current_chunk = []
        current_len = 0
        
        for sentence in sentences:
            s_len = len(sentence)
            if s_len > max_size:
                if current_chunk:
                    chunks.append(" ".join(current_chunk))
                    current_chunk = []
                    current_len = 0
                for i in range(0, s_len, max_size - overlap):
                    chunks.append(sentence[i : i + max_size])
                continue

            if current_len + s_len + 1 > max_size:
                chunks.append(" ".join(current_chunk))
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
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        return chunks

    def powerful_chunking_strategy(self, text: str) -> List[Dict]:
        # [FIX QUAN TRỌNG]: 
        # 1. Bỏ (?m) ở đầu chuỗi.
        # 2. Toàn bộ pattern đã được bao trong 1 group lớn (...|...|...) 
        #    để re.split giữ lại delimiter.
        heading_pattern = r'^(\s*(?:Phần|Chương|Điều|Mục|Bài)\s+\d+.*|' \
                          r'\s*[IVX]+\.\s+.*|' \
                          r'\s*\d+\.\s+.*|' \
                          r'\s*\d+\.\d+\.\s+.*|' \
                          r'\s*[a-z]\)\s+.*|' \
                          r'\s*[A-ZÀ-Ỹ\s]{5,50}$)'

        # [FIX]: Truyền trực tiếp heading_pattern, KHÔNG dùng f-string f'({heading_pattern})' 
        # vì nó sẽ tạo ra lồng nhau không cần thiết và gây lỗi vị trí flag.
        try:
            splits = re.split(heading_pattern, text, flags=re.MULTILINE)
        except re.error as e:
            logger.error(f"Regex Error: {e}")
            # Fallback nếu lỗi regex: trả về toàn bộ text là 1 chunk
            return [{"heading": "Nội dung", "content": text}]
        
        all_final_chunks = []
        current_heading = "Giới thiệu / Tổng quan"
        
        # re.split với capturing group sẽ trả về list dạng: [text, heading, text, heading...]
        for i in range(len(splits)):
            segment = splits[i].strip()
            if not segment: continue
            
            # Kiểm tra xem segment này có khớp pattern heading không
            if re.match(heading_pattern, segment, flags=re.MULTILINE):
                current_heading = self.clean_text(segment)
            else:
                # Đây là nội dung
                sub_chunks = self.split_text_into_chunks(segment, self.chunk_size, self.chunk_overlap)
                for sub in sub_chunks:
                    if sub.strip():
                        all_final_chunks.append({
                            "heading": current_heading,
                            "content": sub.strip()
                        })
        return all_final_chunks

    # --- PROCESS & UPDATE ---
    def process_pdf(self, pdf_path: str) -> Tuple[str, str]:
        try:
            if not pdf_path: return "Chưa chọn file.", self._get_processed_files_markdown()
            file_name = Path(pdf_path).name
            current_time = datetime.now()
            timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")

            doc = fitz.open(pdf_path)
            new_docs = []
            new_metas = []

            for page_num in range(len(doc)):
                # [FIX]: Thêm try-except cho load_page để tránh lỗi file PDF hỏng
                try:
                    page = doc.load_page(page_num)
                    text = page.get_text("text")
                except Exception as e:
                    logger.warning(f"Lỗi đọc trang {page_num}: {e}")
                    continue

                if not text.strip(): continue
                
                chunks = self.powerful_chunking_strategy(text)
                img_path = self.image_manifest.get(page_num + 1)

                for chunk in chunks:
                    full_text = f"Tiêu đề: {chunk['heading']}\nNội dung: {chunk['content']}"
                    chunk_id = str(uuid.uuid4())
                    
                    new_docs.append(full_text)
                    new_metas.append({
                        'id': chunk_id,
                        'source_file': file_name,
                        'page_number': page_num + 1,
                        'image_path': img_path,
                        'heading': chunk['heading'],
                        'timestamp': timestamp_str,
                        'datetime_obj': current_time
                    })
            doc.close()
            
            if not new_docs: return "Không đọc được text hoặc PDF bị lỗi.", self._get_processed_files_markdown()

            new_embs = self.embedding_model.encode(new_docs, show_progress_bar=False)
            self.documents.extend(new_docs)
            self.document_metadata.extend(new_metas)
            self.embeddings = new_embs if self.embeddings is None else np.vstack([self.embeddings, new_embs])

            if file_name not in self.processed_files:
                self.processed_files[file_name] = []
            self.processed_files[file_name].append(timestamp_str)

            self.save_db()
            return f"Đã xử lý xong '{file_name}'. Tạo được {len(new_docs)} chunks.", self._get_processed_files_markdown()
        except Exception as e:
            logger.exception("Lỗi xử lý PDF")
            return f"Lỗi: {e}", self._get_processed_files_markdown()

    def manual_update(self, heading: str, content: str) -> Tuple[str, str]:
        heading = heading.strip()
        content = content.strip()
        if not heading or not content:
            return "Thiếu thông tin.", self._get_processed_files_markdown()

        current_time = datetime.now()
        timestamp_str = current_time.strftime("%Y-%m-%d %H:%M:%S")
        
        sub_chunks = self.split_text_into_chunks(content, self.chunk_size, self.chunk_overlap)
        
        new_docs = []
        new_metas = []
        
        for sub_c in sub_chunks:
            full_text = f"Tiêu đề: {heading}\nNội dung: {sub_c}"
            chunk_id = str(uuid.uuid4())
            
            new_docs.append(full_text)
            new_metas.append({
                'id': chunk_id,
                'source_file': "Cập nhật thủ công",
                'page_number': "N/A",
                'image_path': None,
                'heading': heading,
                'timestamp': timestamp_str,
                'datetime_obj': current_time
            })
            
        new_embs = self.embedding_model.encode(new_docs, show_progress_bar=False)
        self.documents.extend(new_docs)
        self.document_metadata.extend(new_metas)
        self.embeddings = new_embs if self.embeddings is None else np.vstack([self.embeddings, new_embs])

        if "Cập nhật thủ công" not in self.processed_files:
            self.processed_files["Cập nhật thủ công"] = []
        self.processed_files["Cập nhật thủ công"].append(f"{heading} ({timestamp_str})")

        self.save_db()
        return f"Đã thêm {len(new_docs)} chunks cho chủ đề '{heading}'", self._get_processed_files_markdown()

    def _get_processed_files_markdown(self) -> str:
        if not self.processed_files: return "Chưa có dữ liệu."
        lines = ["**Tài liệu & Cập nhật:**"]
        for name, info_list in self.processed_files.items():
            lines.append(f"- {name}")
            for info in info_list:
                lines.append(f"  + {info}")
        return "\n".join(lines)

    # --- SEARCH & RANKING ---
    def _rank_by_similarity_and_time(self, candidates: List[Tuple[str, float, dict]]) -> List[Tuple[str, float, dict]]:
        def sort_key(item):
            doc, sim, meta = item
            dt = meta.get("datetime_obj") or datetime.min
            sim_bin = round(sim / self.sim_tolerance) * self.sim_tolerance
            return (-sim_bin, -dt.timestamp())
        candidates.sort(key=sort_key)
        return candidates

    def search_relevant_documents(self, query: str, top_k: int = 5) -> List[Tuple[str, float, dict]]:
        if self.embeddings is None: return []

        q_emb = self.embedding_model.encode([query])
        sims = cosine_similarity(q_emb, self.embeddings)[0]

        candidates = []
        for i in np.argsort(sims)[::-1]:
            s = float(sims[i])
            if s >= self.min_sim_answer:
                candidates.append((self.documents[i], s, self.document_metadata[i]))

        if not candidates: return []
        
        final_candidates = self._rank_by_similarity_and_time(candidates)
        return final_candidates[:top_k]

    def get_related_markdown(self, query: str, limit: int = 5) -> str:
        items = self.search_relevant_documents(query, top_k=limit) 
        if not items: return "Không tìm thấy đoạn liên quan."
        
        lines = [f"### Kết quả tìm kiếm ({len(items)} chunks)"]
        for i, (doc, sim, meta) in enumerate(items, 1):
            h = meta.get('heading', 'No Title')
            src = meta.get('source_file', 'N/A')
            page = meta.get('page_number', 'N/A')
            ts = meta.get('timestamp', 'N/A')
            
            content_show = doc.replace(f"Tiêu đề: {h}", "").replace("Nội dung:", "").strip()
            
            lines.append(f"**{i}. {h}**")
            lines.append(f"- *Nguồn:* {src} (Trang {page}) | *Sim:* {sim:.3f} | *{ts}*")
            lines.append(f"> {content_show}")
            lines.append("\n---")
        return "\n".join(lines)

    def generate_answer(self, query: str, chat_history: List) -> Tuple[str, List, List[Tuple[str, str]]]:
        if not self.documents:
            return "", chat_history + [(query, "Chưa có dữ liệu.")], []

        relevant_docs = self.search_relevant_documents(query, top_k=6) 
        if not relevant_docs:
            return "", chat_history + [(query, "Không tìm thấy thông tin phù hợp.")], []

        context_parts = []
        gallery_images = []
        seen_images = set()

        for idx, (doc, sim, meta) in enumerate(relevant_docs, 1):
            page = meta.get('page_number')
            img_path = meta.get('image_path')
            
            priority_tag = "[MỚI NHẤT]" if idx == 1 else ""
            context_parts.append(
                f"--- Chunk {idx} {priority_tag} (Trang {page}) ---\n{doc}"
            )

            if img_path and img_path not in seen_images and os.path.exists(img_path):
                gallery_images.append((img_path, f"Trang {page}"))
                seen_images.add(img_path)

        full_context = "\n\n".join(context_parts)
        prompt = f"""
Bạn là trợ lý AI. Trả lời câu hỏi dựa trên BỐI CẢNH (Context) bên dưới.
Context bao gồm các đoạn văn bản (chunks) được trích xuất từ tài liệu.

BỐI CẢNH:
{full_context}

CÂU HỎI:
{query}

YÊU CẦU:
1. Kết hợp thông tin từ các chunks để có câu trả lời đầy đủ.
2. Nếu các chunks rời rạc, hãy cố gắng xâu chuỗi chúng theo logic.
3. Luôn ưu tiên thông tin từ chunk có nhãn [MỚI NHẤT] nếu có mâu thuẫn.
"""
        try:
            resp = self.llm.generate_content(prompt)
            answer = resp.text
        except Exception as e:
            answer = f"Lỗi LLM: {e}"

        chat_history.append((query, answer))
        return "", chat_history, gallery_images

# --- UI ---
def create_interface(chatbot: PDFChatbot):
    with gr.Blocks(title="Chunk-Based Memory Chatbot", theme=gr.themes.Soft()) as interface:
        gr.Markdown("## 🤖 Chatbot: Save/Load by Chunks")
        
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Tab("Tải PDF"):
                    pdf_file = gr.File(label="Chọn file PDF", file_types=[".pdf"])
                    pdf_btn = gr.Button("Xử lý PDF & Lưu", variant="secondary")

                with gr.Tab("Cập nhật Thủ công"):
                    man_heading = gr.Textbox(label="Tiêu đề", placeholder="VD: Học phí 2025")
                    man_content = gr.Textbox(label="Nội dung", lines=5)
                    man_btn = gr.Button("Cập nhật ngay", variant="primary")

                status = gr.Textbox(label="Trạng thái", interactive=False)
                file_list_md = gr.Markdown(chatbot._get_processed_files_markdown())
                
                gr.Markdown("---")
                clear_btn = gr.Button("Xóa bộ nhớ", variant="stop")
                debug_md = gr.Markdown("*(Thông tin chunks tìm thấy)*")

            with gr.Column(scale=2):
                chatbot_ui = gr.Chatbot(label="Hội thoại", height=500)
                gallery = gr.Gallery(label="Ảnh minh họa", columns=2, height="auto", object_fit="contain")
                
                msg = gr.Textbox(label="Câu hỏi", placeholder="Nhập câu hỏi...")
                send = gr.Button("Gửi", variant="primary")

        pdf_btn.click(chatbot.process_pdf, inputs=[pdf_file], outputs=[status, file_list_md])
        man_btn.click(chatbot.manual_update, inputs=[man_heading, man_content], outputs=[status, file_list_md])
        clear_btn.click(chatbot.clear_memory, outputs=[chatbot_ui, msg, status, file_list_md, debug_md, gallery])

        def chat_fn(query, history):
            if not query.strip(): return "", history, "...", None
            _, new_hist, imgs = chatbot.generate_answer(query, history)
            debug_info = chatbot.get_related_markdown(query)
            return "", new_hist, debug_info, imgs

        send.click(chat_fn, [msg, chatbot_ui], [msg, chatbot_ui, debug_md, gallery])
        msg.submit(chat_fn, [msg, chatbot_ui], [msg, chatbot_ui, debug_md, gallery])

    return interface

if __name__ == "__main__":
    API_KEY = "AIzaSyDJISM4Dw6UVG4QKmp0r_nTU-C1BroUo9Y"
    MANIFEST = "image_data.json"
    
    if not os.path.exists(MANIFEST):
        print("⚠️ Cảnh báo: Không có file image_data.json")

    bot = PDFChatbot(API_KEY, MANIFEST)
    ui = create_interface(bot)
    ui.launch(share=False)