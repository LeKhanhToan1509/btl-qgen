"""
VietQGen - Vietnamese Question Generator
Streamlit Web App

Features:
- Text input
- PDF upload
- Speech-to-text (microphone)
"""

import streamlit as st
import json
import tempfile
import os
from pathlib import Path

# PDF processing
try:
    import fitz  # PyMuPDF
    HAS_PYMUPDF = True
except ImportError:
    HAS_PYMUPDF = False

# Speech recognition
try:
    import speech_recognition as sr
    HAS_SPEECH = True
except ImportError:
    HAS_SPEECH = False

from vietqgen import VietQGen


# Page config
st.set_page_config(
    page_title="VietQGen - Sinh câu hỏi trắc nghiệm",
    page_icon="📝",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .stApp {
        max-width: 1200px;
        margin: 0 auto;
    }
    .question-card {
        background: #f8f9fa;
        border-radius: 10px;
        padding: 20px;
        margin: 10px 0;
        border-left: 4px solid #4CAF50;
    }
    .correct-answer {
        color: #4CAF50;
        font-weight: bold;
    }
    .option {
        padding: 8px 12px;
        margin: 4px 0;
        border-radius: 5px;
        background: white;
    }
    .option.correct {
        background: #e8f5e9;
        border: 1px solid #4CAF50;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_model():
    """Load VietQGen model (cached)"""
    with st.spinner("Đang tải model... (lần đầu có thể mất vài phút)"):
        generator = VietQGen(use_qa_extraction=True)
    return generator


def extract_text_from_pdf(pdf_file) -> str:
    """Extract text from uploaded PDF"""
    if not HAS_PYMUPDF:
        st.error("Cần cài đặt PyMuPDF: `pip install pymupdf`")
        return ""

    text_parts = []

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(pdf_file.read())
        tmp_path = tmp.name

    try:
        doc = fitz.open(tmp_path)
        for page_num, page in enumerate(doc):
            text = page.get_text()
            if text.strip():
                text_parts.append(text)
        doc.close()
    finally:
        os.unlink(tmp_path)

    return "\n\n".join(text_parts)


def record_speech() -> str:
    """Record speech and convert to text"""
    if not HAS_SPEECH:
        st.error("Cần cài đặt SpeechRecognition: `pip install SpeechRecognition pyaudio`")
        return ""

    recognizer = sr.Recognizer()

    with sr.Microphone() as source:
        st.info("🎤 Đang nghe... Hãy nói vào microphone")
        recognizer.adjust_for_ambient_noise(source, duration=0.5)

        try:
            audio = recognizer.listen(source, timeout=10, phrase_time_limit=30)
            st.info("🔄 Đang chuyển đổi...")

            # Use Google Speech Recognition (supports Vietnamese)
            text = recognizer.recognize_google(audio, language="vi-VN")
            return text

        except sr.WaitTimeoutError:
            st.warning("Không nghe thấy gì. Hãy thử lại.")
        except sr.UnknownValueError:
            st.warning("Không nhận dạng được giọng nói. Hãy nói rõ hơn.")
        except sr.RequestError as e:
            st.error(f"Lỗi kết nối: {e}")

    return ""


def display_questions(questions: list):
    """Display generated questions"""
    if not questions:
        st.warning("Không tạo được câu hỏi nào. Hãy thử với văn bản dài hơn.")
        return

    st.success(f"✅ Đã tạo {len(questions)} câu hỏi!")

    for q in questions:
        with st.expander(f"Câu {q['id']}: {q['question']}", expanded=True):
            # Display options
            options = q.get('options', [])
            correct_idx = q.get('correct_index', 0)

            for i, opt in enumerate(options):
                if i == correct_idx:
                    st.markdown(f"✅ **{chr(65+i)}. {opt}**")
                else:
                    st.markdown(f"⬜ {chr(65+i)}. {opt}")

            # Show context
            if q.get('context'):
                st.caption(f"📖 Ngữ cảnh: {q['context'][:200]}...")


def main():
    # Header
    st.title("📝 VietQGen")
    st.markdown("**Sinh câu hỏi trắc nghiệm từ văn bản tiếng Việt**")
    st.markdown("---")

    # Load model
    generator = load_model()

    # Sidebar settings
    with st.sidebar:
        st.header("⚙️ Cài đặt")
        max_questions = st.slider("Số câu hỏi tối đa", 1, 10, 5)
        num_options = st.slider("Số lựa chọn mỗi câu", 3, 5, 4)

        st.markdown("---")
        st.markdown("### 📦 Thư viện")
        st.markdown(f"- PyMuPDF (PDF): {'✅' if HAS_PYMUPDF else '❌'}")
        st.markdown(f"- SpeechRecognition: {'✅' if HAS_SPEECH else '❌'}")

        if not HAS_PYMUPDF:
            st.code("pip install pymupdf", language="bash")
        if not HAS_SPEECH:
            st.code("pip install SpeechRecognition pyaudio", language="bash")

    # Input tabs
    tab1, tab2, tab3 = st.tabs(["📝 Nhập văn bản", "📄 Upload PDF", "🎤 Giọng nói"])

    input_text = ""

    with tab1:
        st.markdown("### Nhập hoặc dán văn bản tiếng Việt")
        input_text = st.text_area(
            "Văn bản",
            height=200,
            placeholder="Nhập văn bản tiếng Việt tại đây...\n\nVí dụ: Trường Đại học Bách khoa Hà Nội được thành lập năm 1956...",
            label_visibility="collapsed"
        )

    with tab2:
        st.markdown("### Upload file PDF")
        uploaded_file = st.file_uploader(
            "Chọn file PDF",
            type=["pdf"],
            label_visibility="collapsed"
        )

        if uploaded_file:
            with st.spinner("Đang đọc PDF..."):
                pdf_text = extract_text_from_pdf(uploaded_file)
                if pdf_text:
                    st.success(f"Đã trích xuất {len(pdf_text)} ký tự")
                    input_text = pdf_text

                    with st.expander("Xem nội dung PDF"):
                        st.text(pdf_text[:2000] + ("..." if len(pdf_text) > 2000 else ""))

    with tab3:
        st.markdown("### Nói vào microphone")

        col1, col2 = st.columns([1, 3])
        with col1:
            if st.button("🎤 Bắt đầu ghi âm", type="primary"):
                speech_text = record_speech()
                if speech_text:
                    st.session_state['speech_text'] = speech_text

        if 'speech_text' in st.session_state and st.session_state['speech_text']:
            st.success("Đã nhận dạng:")
            input_text = st.text_area(
                "Chỉnh sửa nếu cần",
                value=st.session_state['speech_text'],
                height=100
            )

    st.markdown("---")

    # Generate button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        generate_btn = st.button(
            "🚀 Sinh câu hỏi",
            type="primary",
            use_container_width=True,
            disabled=len(input_text.strip()) < 50
        )

    if len(input_text.strip()) < 50 and len(input_text.strip()) > 0:
        st.warning("⚠️ Văn bản quá ngắn. Cần ít nhất 50 ký tự.")

    # Generate questions
    if generate_btn and input_text.strip():
        with st.spinner("Đang sinh câu hỏi..."):
            result = generator.predict_mcq({
                "input_text": input_text,
                "max_questions": max_questions
            })

        questions = result.get("questions", [])
        time_taken = result.get("time_taken", 0)

        st.markdown(f"⏱️ Thời gian: {time_taken}s")

        # Display questions
        display_questions(questions)

        # Download JSON
        if questions:
            st.markdown("---")
            json_str = json.dumps(questions, ensure_ascii=False, indent=2)
            st.download_button(
                "📥 Tải JSON",
                data=json_str,
                file_name="questions.json",
                mime="application/json"
            )


if __name__ == "__main__":
    main()
