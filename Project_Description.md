# Food_Sentiment_Benchmark_TF-IDF_to_DistilBERT

---

## وصف المشروع بالعربي

قمت ببناء pipeline متكامل لتحليل المشاعر على مجموعة بيانات مراجعات الطعام من Amazon والتي تحتوي على أكثر من 500,000 مراجعة. بدأت بتنظيف البيانات وإزالة المكررات وتحويل التقييمات النجمية إلى تصنيفات ثنائية (إيجابي/سلبي)، ثم أجريت تحليلاً استكشافياً شاملاً باستخدام Word Clouds ورسوم بيانية. طبّقت نموذجين كلاسيكيين (Logistic Regression و Naive Bayes) باستخدام TF-IDF، ثم قارنتهما بنموذج DistilBERT بعد Fine-tuning. أظهرت النتائج أن DistilBERT يتفوق في الدقة بينما Logistic Regression يتميز في السرعة.

---

## Project Description (English)

Built a complete end-to-end NLP pipeline for binary sentiment analysis on the Amazon Fine Food Reviews dataset (500K+ reviews). The project covers data cleaning, deduplication, label engineering (star ratings → Positive/Negative), and exploratory data analysis with word clouds and frequency plots. Applied TF-IDF vectorization to train and evaluate two classical ML models (Logistic Regression & Multinomial Naive Bayes), then fine-tuned DistilBERT using the HuggingFace Trainer API. Final results are compared across Accuracy, Precision, Recall, and F1-score, with a custom inference function for real-time sentiment prediction on new reviews.

---

## ما الذي تم في هذا المشروع — خطوة بخطوة

| # | الخطوة | التفاصيل |
|---|--------|----------|
| 1 | **تحميل البيانات** | تحميل ملف Reviews.csv وعرض الشكل العام والأعمدة والقيم المفقودة |
| 2 | **تنظيف البيانات** | إزالة المكررات، حذف القيم الفارغة، تحويل النجوم إلى (Positive / Negative) وحذف المحايد |
| 3 | **تنظيف النصوص** | تحويل للحروف الصغيرة، إزالة HTML والروابط والأرقام وعلامات الترقيم والـ Stopwords، ثم Lemmatization |
| 4 | **التحليل الاستكشافي EDA** | رسم توزيع التصنيفات، Word Clouds للإيجابي والسلبي، أكثر 20 كلمة تكراراً، تحليل طول المراجعات |
| 5 | **استخراج الميزات** | تحويل النصوص إلى vectors باستخدام TF-IDF مع Unigrams + Bigrams (50,000 feature) |
| 6 | **نماذج ML الكلاسيكية** | تدريب Logistic Regression و Multinomial Naive Bayes وتقييمهما |
| 7 | **مقاييس التقييم** | حساب Accuracy, Precision, Recall, F1-Score ورسم Confusion Matrix لكل نموذج |
| 8 | **Fine-tuning DistilBERT** | تحميل النموذج المدرب مسبقاً، Tokenization، بناء HuggingFace Dataset، وتدريبه على البيانات |
| 9 | **إعداد التدريب** | استخدام Trainer API مع ضبط Epochs, Batch Size, Learning Rate, Warmup Steps |
| 10 | **مقارنة النماذج** | مقارنة شاملة بين جميع النماذج في جدول وHeatmap |
| 11 | **الاستنتاج (Inference)** | دالة جاهزة لتحليل أي مراجعة جديدة وإرجاع التصنيف مع نسبة الثقة |
| 12 | **حفظ النموذج** | حفظ النموذج والـ Tokenizer للاستخدام مستقبلاً |

---

## التقنيات المستخدمة

- **Python** — pandas, numpy, matplotlib, seaborn, wordcloud
- **NLP** — NLTK (stopwords, lemmatization), scikit-learn (TF-IDF)
- **Machine Learning** — scikit-learn (Logistic Regression, Naive Bayes)
- **Deep Learning** — PyTorch, HuggingFace Transformers (DistilBERT), Datasets, Evaluate

