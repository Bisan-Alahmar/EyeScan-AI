# EyeScan-AI
AI-powered system for Diabetic Retinopathy detection and grading (0-4) using EfficientNet-B0 and Grad-CAM.

نظام طبي ذكي للكشف المبكر عن اعتلال الشبكية السكري (Diabetic Retinopathy) وتصنيف درجات الإصابة من 0 إلى 4 باستخدام الذكاء الاصطناعي.

## مكونات المشروع (Tech Stack)
- **AI Model:** EfficientNet-B0 (Transfer Learning using PyTorch) trained on APTOS 2019 Dataset.
- **Image Processing:** OpenCV (Resize, Normalize, Quality Check).
- **Explainable AI:** Grad-CAM لتوليد خرائط حرارية توضح مناطق تركيز النموذج.
- **Backend:** Python Flask API.
- **Frontend:** HTML, CSS, JavaScript.

## الميزات الرئيسية
1. **تصنيف دقيق:** تحديد درجة اعتلال الشبكية السكري (من 0 إلى 4).
2. **تفسير بصري (Grad-CAM):** عرض خريطة حرارية بجانب صورة الشبكية لزيادة موثوقية النتيجة.
3. **تقرير عربي ذكي:** شرح مبسط لنتيجة الفحص باللغة العربية.
4. **متابعة التطور (Progress Tracker):** مقارنة الفحوصات السابقة بالحالية.
