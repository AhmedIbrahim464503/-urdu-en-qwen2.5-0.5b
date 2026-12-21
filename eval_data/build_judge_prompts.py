#!/usr/bin/env python
"""Builds eval_data/judge_prompts.jsonl: 60 hand-written bilingual prompts (original text, never used for training).

Layout (10 prompts per cell):  task in {qa, summarization, translation}  x  instruction language in {ur, en}.
Translation: 5 ur->en + 5 en->ur inside each instruction-language cell, so both directions are covered with both
instruction languages.  `expected_lang` is the language the answer must be written in; `reference` is a gold answer
or hint shown to the judge (and used for chrF on translation).
"""
import json
from pathlib import Path

rows = []


def add(task, ilang, elang, prompt, reference=None, **extra):
    rows.append({"id": f"{task}-{ilang}-{sum(1 for r in rows if r['task']==task and r['instruction_lang']==ilang)+1:02d}",
                 "task": task, "instruction_lang": ilang, "expected_lang": elang, "prompt": prompt, "reference": reference, **extra})


# ----------------------------------------------------------------------------- QA (Urdu)
QA_UR = [
    ("پاکستان کا دارالحکومت کون سا شہر ہے؟ مختصر جواب دیں۔", "اسلام آباد"),
    ("پانی کا کیمیائی فارمولا کیا ہے اور یہ کن عناصر سے مل کر بنتا ہے؟", "H2O؛ ہائیڈروجن اور آکسیجن"),
    ("علامہ محمد اقبال کون تھے اور وہ کس لیے مشہور ہیں؟", "شاعرِ مشرق اور مفکر؛ انہوں نے مسلمانوں کے لیے علیحدہ وطن کا تصور پیش کیا؛ بانگِ درا اور دیگر شعری مجموعے"),
    ("پاکستان کا قومی کھیل کون سا ہے؟", "ہاکی (سرکاری طور پر؛ کرکٹ سب سے مقبول کھیل ہے)"),
    ("دریائے سندھ کہاں سے نکلتا ہے اور کس سمندر میں گرتا ہے؟", "تبت کے علاقے سے نکلتا ہے اور بحیرۂ عرب میں گرتا ہے"),
    ("ایک ہفتے میں کتنے دن ہوتے ہیں؟ ان کے نام اردو میں بتائیں۔", "سات دن: پیر، منگل، بدھ، جمعرات، جمعہ، ہفتہ، اتوار"),
    ("اگر ایک کتاب کی قیمت 250 روپے ہے اور میں 4 کتابیں خریدوں تو کل کتنی رقم دینی ہوگی؟ حل بھی لکھیں۔", "250 × 4 = 1000 روپے"),
    ("صبح جلدی اٹھنے کے تین فوائد بیان کریں۔", None),
    ("موسمیاتی تبدیلی کیا ہے اور اس کی دو بڑی وجوہات کیا ہیں؟", "زمین کے درجۂ حرارت اور موسمی نظام میں طویل مدتی تبدیلی؛ وجوہات: گرین ہاؤس گیسوں کا اخراج (فوسل ایندھن)، جنگلات کی کٹائی"),
    ("مصنوعی ذہانت کیا ہے؟ آسان الفاظ میں سمجھائیں۔", None),
]
for p, r in QA_UR:
    add("qa", "ur", "ur", p, r)

# ----------------------------------------------------------------------------- QA (English)
QA_EN = [
    ("What is the capital of Japan?", "Tokyo"),
    ("Explain photosynthesis in two or three sentences.", "Plants use sunlight, water and carbon dioxide to make glucose and release oxygen."),
    ("Who wrote the play Romeo and Juliet?", "William Shakespeare"),
    ("If a train travels 60 km in 1.5 hours, what is its average speed? Show your work.", "60 / 1.5 = 40 km/h"),
    ("What is the difference between weather and climate?", "Weather is short-term atmospheric conditions; climate is the long-term average pattern."),
    ("Name three renewable sources of energy and briefly describe one of them.", "e.g. solar, wind, hydro, geothermal, biomass"),
    ("Why is the sky blue?", "Rayleigh scattering: shorter blue wavelengths are scattered more by air molecules."),
    ("List the planets of the solar system in order from the Sun.", "Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune"),
    ("Give two practical tips for learning a new language effectively.", None),
    ("What does CPU stand for and what does it do?", "Central Processing Unit; it executes instructions and performs the computer's calculations."),
]
for p, r in QA_EN:
    add("qa", "en", "en", p, r)

# ----------------------------------------------------------------------------- Summarisation (Urdu)
SUM_UR = [
    ("پاکستان میں حالیہ برسوں کے دوران شدید بارشوں اور سیلاب نے لاکھوں لوگوں کو متاثر کیا ہے۔ ماہرین کے مطابق موسمیاتی تبدیلی کی وجہ سے مون سون کی بارشیں پہلے سے زیادہ شدید ہو گئی ہیں اور گلیشیئر تیزی سے پگھل رہے ہیں۔ سیلاب کے باعث کھڑی فصلیں تباہ ہوئیں، ہزاروں مکانات بہہ گئے اور بہت سے خاندان بے گھر ہو گئے۔ حکومت اور فلاحی اداروں نے امدادی کارروائیاں شروع کیں، لیکن ماہرین کا کہنا ہے کہ مستقبل میں ایسے نقصانات سے بچنے کے لیے بہتر منصوبہ بندی اور نکاسیٔ آب کے نظام کی ضرورت ہے۔",
     "موسمیاتی تبدیلی سے پاکستان میں شدید سیلاب آئے جن سے بڑی تباہی ہوئی، اور ماہرین بہتر منصوبہ بندی اور نکاسیٔ آب پر زور دیتے ہیں۔"),
    ("اردو زبان کا آغاز برصغیر میں مختلف زبانوں اور تہذیبوں کے ملاپ سے ہوا۔ اس پر عربی، فارسی اور ترکی کے گہرے اثرات ہیں جبکہ اس کی بنیادی ساخت ہندی سے ملتی ہے۔ مغل دور میں فوجی لشکروں اور بازاروں میں بولی جانے والی یہ زبان آہستہ آہستہ ادب اور شاعری کی زبان بن گئی۔ آج اردو پاکستان کی قومی زبان ہے اور دنیا کے کئی ممالک میں کروڑوں لوگ اسے بولتے اور سمجھتے ہیں۔",
     "اردو مختلف زبانوں کے ملاپ سے وجود میں آئی، اب پاکستان کی قومی زبان ہے اور دنیا بھر میں بولی جاتی ہے۔"),
    ("کرکٹ پاکستان میں سب سے مقبول کھیل ہے۔ گلی محلوں سے لے کر بڑے اسٹیڈیمز تک ہر جگہ بچے اور نوجوان یہ کھیل کھیلتے نظر آتے ہیں۔ پاکستان نے سنہ 1992 میں ون ڈے کرکٹ کا عالمی کپ جیتا تھا جو آج بھی قوم کے لیے فخر کا باعث ہے۔ حالیہ برسوں میں پاکستان سپر لیگ نے نئے کھلاڑیوں کو اپنی صلاحیتیں دکھانے کا موقع دیا ہے اور اس سے ملک میں کرکٹ کا شوق مزید بڑھ گیا ہے۔",
     "کرکٹ پاکستان کا مقبول ترین کھیل ہے، جس کی مقبولیت میں 1992 کا عالمی کپ اور پاکستان سپر لیگ نمایاں ہیں۔"),
    ("کورونا وبا کے دوران تعلیمی ادارے بند ہوئے تو آن لائن تعلیم کا رجحان تیزی سے بڑھا۔ طلبہ نے گھر بیٹھے ویڈیو لیکچرز کے ذریعے پڑھائی جاری رکھی۔ اس طریقے سے وقت اور سفر کی بچت ہوئی، لیکن دیہی علاقوں میں انٹرنیٹ کی سہولت نہ ہونے کی وجہ سے بہت سے بچے پیچھے رہ گئے۔ اساتذہ کا کہنا ہے کہ آن لائن تعلیم روایتی کلاس روم کا مکمل متبادل نہیں بلکہ اس کی معاون ہو سکتی ہے۔",
     "وبا کے دوران آن لائن تعلیم بڑھی جس سے وقت بچا مگر انٹرنیٹ نہ ہونے سے دیہی بچے پیچھے رہ گئے؛ یہ کلاس روم کا متبادل نہیں، معاون ہے۔"),
    ("صحت مند رہنے کے لیے متوازن غذا بہت ضروری ہے۔ ہمیں روزانہ پھل، سبزیاں، دالیں اور اناج کھانے چاہییں اور تلی ہوئی اور میٹھی چیزوں کا استعمال کم کرنا چاہیے۔ ڈاکٹروں کے مطابق روزانہ کم از کم آٹھ گلاس پانی پینا اور تیس منٹ ورزش کرنا بھی صحت کے لیے مفید ہے۔ غیر متوازن غذا سے موٹاپا، ذیابیطس اور دل کی بیماریاں لاحق ہو سکتی ہیں۔",
     "متوازن غذا، پانی اور ورزش صحت کے لیے ضروری ہیں، ورنہ موٹاپا، ذیابیطس اور دل کی بیماریاں ہو سکتی ہیں۔"),
    ("درخت ہمارے ماحول کے لیے بہت اہم ہیں۔ یہ ہوا سے کاربن ڈائی آکسائیڈ جذب کر کے آکسیجن خارج کرتے ہیں، گرمی کو کم کرتے ہیں اور بارش لانے میں مدد دیتے ہیں۔ درختوں کی جڑیں مٹی کو جکڑے رکھتی ہیں جس سے زمین کا کٹاؤ اور سیلاب کا خطرہ کم ہوتا ہے۔ اسی لیے ہر سال لاکھوں پودے لگانے کی مہمات چلائی جاتی ہیں اور شہریوں کو شجرکاری کی ترغیب دی جاتی ہے۔",
     "درخت آکسیجن دیتے ہیں، گرمی اور کٹاؤ کم کرتے ہیں، اس لیے شجرکاری کی مہمات چلائی جاتی ہیں۔"),
    ("موبائل فون آج کی زندگی کا لازمی حصہ بن چکا ہے۔ اس کے ذریعے ہم دور بیٹھے لوگوں سے بات کر سکتے ہیں، معلومات حاصل کر سکتے ہیں اور آن لائن خریداری بھی کر سکتے ہیں۔ تاہم اس کے حد سے زیادہ استعمال کے نقصانات بھی ہیں۔ ماہرین کے مطابق زیادہ دیر اسکرین دیکھنے سے آنکھوں کی تکلیف، نیند کی کمی اور توجہ میں کمی جیسے مسائل پیدا ہوتے ہیں، خاص طور پر بچوں اور نوجوانوں میں۔",
     "موبائل فون بہت مفید ہے مگر اس کا حد سے زیادہ استعمال آنکھوں، نیند اور توجہ کے مسائل پیدا کرتا ہے۔"),
    ("کراچی میں ٹریفک کا مسئلہ دن بدن سنگین ہوتا جا رہا ہے۔ شہر کی آبادی بہت تیزی سے بڑھی ہے مگر سڑکوں اور پبلک ٹرانسپورٹ کا نظام اس رفتار سے بہتر نہیں ہو سکا۔ نتیجتاً لوگ گھنٹوں ٹریفک میں پھنسے رہتے ہیں جس سے وقت اور ایندھن ضائع ہوتا ہے اور فضائی آلودگی بھی بڑھتی ہے۔ ماہرین کا خیال ہے کہ جدید بس سروس اور سرکلر ریلوے جیسے منصوبے اس مسئلے کو کم کر سکتے ہیں۔",
     "آبادی بڑھنے اور ناکافی ٹرانسپورٹ سے کراچی میں ٹریفک کا مسئلہ بڑھ گیا ہے، جسے بس سروس اور سرکلر ریلوے سے کم کیا جا سکتا ہے۔"),
    ("قائداعظم محمد علی جناح 25 دسمبر 1876 کو کراچی میں پیدا ہوئے۔ انہوں نے انگلستان سے قانون کی تعلیم حاصل کی اور وکیل کے طور پر نام کمایا۔ بعد میں وہ آل انڈیا مسلم لیگ کے رہنما بنے اور مسلمانوں کے لیے ایک علیحدہ وطن کے قیام کی جدوجہد کی۔ ان کی قیادت میں 14 اگست 1947 کو پاکستان وجود میں آیا اور وہ اس کے پہلے گورنر جنرل بنے۔",
     "قائداعظم کراچی میں پیدا ہوئے، وکیل اور مسلم لیگ کے رہنما بنے، اور ان کی قیادت میں 1947 میں پاکستان بنا جس کے وہ پہلے گورنر جنرل تھے۔"),
    ("پاکستان کو آنے والے برسوں میں پانی کی شدید قلت کا سامنا ہو سکتا ہے۔ آبادی میں تیزی سے اضافہ، زراعت میں پانی کا بے جا استعمال اور ذخیرہ کرنے کی محدود صلاحیت اس مسئلے کی بڑی وجوہات ہیں۔ ماہرین تجویز کرتے ہیں کہ نئے ڈیم بنائے جائیں، بارش کا پانی محفوظ کیا جائے اور کسانوں کو جدید طریقۂ آبپاشی اپنانے کی ترغیب دی جائے۔",
     "آبادی، پانی کے بے جا استعمال اور محدود ذخیرے سے پانی کی قلت کا خطرہ ہے، جس کے حل کے لیے ڈیم، بارانی پانی کا ذخیرہ اور جدید آبپاشی تجویز کی جاتی ہے۔"),
]
UR_SUM_INSTR = ["درج ذیل متن کا دو جملوں میں خلاصہ لکھیں:\n\n{x}", "اس عبارت کا مختصر خلاصہ بیان کریں:\n\n{x}"]
for i, (x, r) in enumerate(SUM_UR):
    add("summarization", "ur", "ur", UR_SUM_INSTR[i % 2].format(x=x), r)

# ----------------------------------------------------------------------------- Summarisation (English)
SUM_EN = [
    ("Remote work has become common since the pandemic. Employees save commuting time and often report better work-life balance, while companies can hire talent from anywhere. However, some workers feel isolated and find it harder to separate work from home life. Many firms now use a hybrid model in which staff spend a few days in the office and the rest at home.",
     "Remote work saves time and widens hiring but can cause isolation, so many companies now use a hybrid model."),
    ("Coral reefs cover less than one percent of the ocean floor but support about a quarter of all marine species. Rising sea temperatures cause corals to expel the algae that give them colour and food, a process called bleaching. Pollution and overfishing add further stress. Scientists warn that without cuts in greenhouse gas emissions, most reefs could be lost within decades.",
     "Coral reefs shelter a quarter of marine life but are threatened by warming seas, pollution and overfishing."),
    ("Around 1440, Johannes Gutenberg introduced a movable-type printing press in Europe. Books, once copied slowly by hand, could now be produced quickly and cheaply. Literacy spread, ideas travelled faster, and the press played a major role in the Renaissance and the Reformation. Historians often call it one of the most important inventions of the second millennium.",
     "Gutenberg's printing press made books cheap and spread literacy and ideas, driving the Renaissance and Reformation."),
    ("Sleep is essential for physical and mental health. During sleep the brain consolidates memories and the body repairs tissue. Adults generally need seven to nine hours per night, yet many sleep far less. Chronic sleep deprivation is linked to poor concentration, a weaker immune system and a higher risk of heart disease and diabetes. Experts advise keeping a regular schedule and avoiding screens before bed.",
     "Adults need seven to nine hours of sleep to stay healthy; too little harms concentration and raises disease risk, so keep a regular routine."),
    ("Electric cars are growing in popularity because they produce no tailpipe emissions and are cheaper to run than petrol vehicles. Battery prices have fallen, and more charging stations are being built. Still, buyers worry about the high upfront cost, limited range on long trips and the time it takes to charge. Manufacturers are working on faster charging and cheaper batteries to address these concerns.",
     "Electric cars are clean and cheap to run, but cost, range and charging time still worry buyers; manufacturers are improving batteries."),
    ("Urban gardening lets city residents grow vegetables and herbs on balconies, rooftops and in community plots. It provides fresh food, makes neighbourhoods greener and can reduce summer heat. Community gardens also bring neighbours together. The main challenges are limited space, polluted soil in some areas and the time needed to look after the plants.",
     "Urban gardening gives city dwellers fresh food and greener, friendlier neighbourhoods, despite limited space and soil problems."),
    ("Honeybees pollinate a large share of the fruits, vegetables and nuts that people eat. In recent years beekeepers have reported sharp declines in bee colonies, blamed on pesticides, loss of habitat, parasites and disease. Without bees, crop yields would fall and food prices would rise. Planting flowers and limiting pesticide use can help protect these insects.",
     "Honeybees are vital pollinators whose numbers are falling due to pesticides, habitat loss and disease; planting flowers and cutting pesticides can help."),
    ("Recycling turns used materials such as paper, glass, metal and plastic into new products. It saves energy and raw materials, reduces the waste sent to landfills and cuts pollution. However, recycling only works if materials are sorted properly; contaminated items can spoil a whole batch. Many cities therefore run education campaigns that teach residents what can and cannot be recycled.",
     "Recycling saves resources and reduces waste, but it needs proper sorting, so cities educate residents about what to recycle."),
    ("Training for a marathon usually takes about four months. Runners build up their weekly distance gradually, adding one long run each week, and include rest days so the body can recover. Good shoes, enough sleep and a balanced diet matter as much as the miles. Beginners are advised to avoid increasing their distance by more than ten percent per week to prevent injuries.",
     "Marathon training takes around four months of gradual mileage increases with rest, good nutrition and sleep, avoiding rapid jumps to prevent injury."),
    ("The internet began in the 1960s as a research network connecting a few American universities. In 1989 Tim Berners-Lee invented the World Wide Web, which made it easy to publish and browse pages. Within two decades, billions of people were online, and the internet had transformed shopping, communication, entertainment and education. Today it is considered essential infrastructure in most countries.",
     "The internet grew from a 1960s research network, and the web in 1989 made it accessible, transforming daily life for billions."),
]
EN_SUM_INSTR = ["Summarize the following passage in two sentences:\n\n{x}", "Write a short summary of this text:\n\n{x}"]
for i, (x, r) in enumerate(SUM_EN):
    add("summarization", "en", "en", EN_SUM_INSTR[i % 2].format(x=x), r)

# ----------------------------------------------------------------------------- Translation
UR2EN = [
    ("بارش کی وجہ سے آج کا میچ منسوخ کر دیا گیا ہے۔", "Today's match has been cancelled because of the rain."),
    ("میری والدہ ہر روز صبح سویرے اٹھ کر ناشتہ تیار کرتی ہیں۔", "My mother wakes up early every morning and prepares breakfast."),
    ("حکومت نے نئے تعلیمی سال کے لیے مفت کتابیں فراہم کرنے کا اعلان کیا ہے۔", "The government has announced that it will provide free books for the new academic year."),
    ("کراچی پاکستان کا سب سے بڑا شہر اور اہم تجارتی مرکز ہے۔", "Karachi is the largest city of Pakistan and an important commercial hub."),
    ("براہِ کرم اجلاس شروع ہونے سے دس منٹ پہلے پہنچ جائیں۔", "Please arrive ten minutes before the meeting begins."),
    ("اس ہسپتال میں مریضوں کا مفت علاج کیا جاتا ہے۔", "Patients are treated free of charge at this hospital."),
    ("سردیوں کی چھٹیوں میں ہم نے شمالی علاقوں کی سیر کا منصوبہ بنایا ہے۔", "We have planned a trip to the northern areas during the winter holidays."),
    ("اگر تم محنت کرو گے تو امتحان میں ضرور کامیاب ہو جاؤ گے۔", "If you work hard, you will surely pass the exam."),
    ("انٹرنیٹ نے دنیا بھر کے لوگوں کو ایک دوسرے کے قریب کر دیا ہے۔", "The internet has brought people around the world closer to each other."),
    ("کل میں اپنے دوستوں کے ساتھ لاہور جا رہا ہوں۔", "Tomorrow I am going to Lahore with my friends."),
]
EN2UR = [
    ("The library opens at nine o'clock every morning.", "لائبریری ہر صبح نو بجے کھلتی ہے۔"),
    ("Please send me the report by Friday evening.", "براہِ کرم رپورٹ جمعے کی شام تک مجھے بھیج دیں۔"),
    ("My brother is studying engineering at a university in Islamabad.", "میرا بھائی اسلام آباد کی ایک یونیورسٹی میں انجینئرنگ پڑھ رہا ہے۔"),
    ("The weather is very pleasant today, so let us go for a walk.", "آج موسم بہت خوشگوار ہے، چلو سیر کے لیے چلتے ہیں۔"),
    ("Healthy food and regular exercise are the keys to a long life.", "صحت بخش غذا اور باقاعدہ ورزش لمبی عمر کی کنجی ہیں۔"),
    ("The students are preparing for their final examinations.", "طلبہ اپنے سالانہ امتحانات کی تیاری کر رہے ہیں۔"),
    ("She bought a new phone because her old one stopped working.", "اس نے نیا فون خریدا کیونکہ اس کا پرانا فون کام کرنا چھوڑ گیا تھا۔"),
    ("Farmers in this region mainly grow wheat and cotton.", "اس علاقے کے کسان بنیادی طور پر گندم اور کپاس اگاتے ہیں۔"),
    ("Technology has changed the way we communicate with each other.", "ٹیکنالوجی نے ہمارے ایک دوسرے سے رابطہ کرنے کا طریقہ بدل دیا ہے۔"),
    ("I would like to book a table for four people at eight o'clock.", "میں آٹھ بجے چار افراد کے لیے ایک میز بک کروانا چاہتا ہوں۔"),
]
I_UR_TO_EN = "اس جملے کا انگریزی میں ترجمہ کریں:\n\n{x}"
I_UR_TO_UR = "اس جملے کا اردو میں ترجمہ کریں:\n\n{x}"
I_EN_TO_EN = "Translate the following sentence into English:\n\n{x}"
I_EN_TO_UR = "Translate the following sentence into Urdu:\n\n{x}"
# Urdu-instruction cell: 5 ur->en + 5 en->ur ; English-instruction cell: 5 ur->en + 5 en->ur (disjoint sentences)
for k, (src, ref) in enumerate(UR2EN):
    if k < 5:
        add("translation", "ur", "en", I_UR_TO_EN.format(x=src), ref, direction="ur->en")
    else:
        add("translation", "en", "en", I_EN_TO_EN.format(x=src), ref, direction="ur->en")
for k, (src, ref) in enumerate(EN2UR):
    if k < 5:
        add("translation", "ur", "ur", I_UR_TO_UR.format(x=src), ref, direction="en->ur")
    else:
        add("translation", "en", "ur", I_EN_TO_UR.format(x=src), ref, direction="en->ur")

if __name__ == "__main__":
    out = Path(__file__).parent / "judge_prompts.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    from collections import Counter
    print(len(rows), "prompts ->", out)
    print(Counter((r["task"], r["instruction_lang"], r["expected_lang"]) for r in rows))
