import io
import streamlit as st
import torch
from transformers import ViTImageProcessor, AutoTokenizer, VisionEncoderDecoderModel
from PIL import Image

# Функция загрузки изображения
@st.cache_resource
def load_model():
    model_name = "kha-white/manga-ocr-base"
    image_processor = ViTImageProcessor.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)
    
    # Настройка модели для генерации (как в рабочем решении)
    model.config.decoder_start_token_id = tokenizer.cls_token_id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.eos_token_id = tokenizer.sep_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return image_processor, tokenizer, model, device

def load_image():
    uploaded_file = st.file_uploader('Выберите изображение для распознавания', type=['png', 'jpg', 'jpeg'])
    if uploaded_file is not None:
        image_data = uploaded_file.getvalue()
        st.image(image_data)
        return Image.open(io.BytesIO(image_data)).convert('RGB')
    return None

# Заголовок приложения
st.title('🇯🇵 Распознай японский текст с изображения (Manga OCR)!')

# Загрузка модели один раз
image_processor, tokenizer, model, device = load_model()

# Загрузка изображения
img = load_image()

# Кнопка распознавания
if st.button('Распознать изображение') and img is not None:
    with st.spinner('Распознавание текста... Это может занять несколько секунд.'):
        # Обработка изображения
        pixel_values = image_processor(img, return_tensors="pt").pixel_values.to(device)
        
        # Генерация текста
        generated_ids = model.generate(pixel_values)
        generated_text = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        
        st.success('✅ Распознавание завершено!')
        st.markdown('**🇯🇵 Японский текст:**')
        st.markdown(f'`{generated_text}`')
