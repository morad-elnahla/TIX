"""Low-latency, deterministic conversational turns for the Egyptian TIX assistant.

Do not call the catalogue or an LLM for obvious greetings and social turns.
Never guess inventory, prices, delivery times or product availability.
Anything shopping-related passes through the normal, catalogue-grounded pipeline.
"""
from __future__ import annotations

import re

from agent.guards import normalize

# A shopping request must not be swallowed by a social greeting prefix.
_SHOP = re.compile(
    r"(?:\b(?:سماعه|سماعات|هودي|تيشيرت|بلوزه|فستان|هدوم|لبس|منتج|منتجات|"
    r"سعر|اسعار|خصم|خصومات|عروض|عرض|اشتري|شراء|اطلب|ارخص|غالي|جنيه|"
    r"اكلات|سناكس|شيبسي|شوكولاته|عصير|مشروبات|موبايل|لابتوب|حذاء|شنطه|"
    r"headphones|hoodie|products?|price|discount|buy|shop)\b|\d+)",
    flags=re.IGNORECASE,
)


def casual_reply(text: str) -> str | None:
    """A short helpful answer or None if the turn needs normal product handling."""
    t = re.sub(r"[\s،,.!?؟؛:]+", " ", normalize(text)).strip()
    if not t or len(t) > 115 or _SHOP.search(t):
        return None
    if re.search(r"(?:^|\s)(?:ازيك|اخبارك|عامل ايه|عامله ايه|كيفك|اخبار الدنيا|"
                 r"صباح الخير|مساء الخير|سلام عليكم|السلام عليكم|اهلا|اهلين|هلا|هاي|"
                 r"hi|hello|hey)(?:\s|$)", t):
        return "يا أهلاً بيك 😄 أنا تمام الحمد لله! إنت أخبارك إيه؟ تحب ندردش شوية ولا أساعدك تلاقي حاجة حلوة؟"
    if re.search(r"(?:^|\s)(?:جعان|جعانه|جوعان|جوعانه|نفسي اكل|انا جعت)(?:\s|$)", t):
        return "يا نهار أبيض، كُل حاجة الأول 😄 نفسك في حاجة مسكرة ولا مالحة؟ أقدر أشوفلك سناكس ومشروبات من الموجود في TIX لو تحب."
    if re.search(r"(?:^|\s)(?:زهقان|زهقانه|مخنوق|متضايق|مضايق)(?:\s|$)", t):
        return "إيه بس، مالك؟ 😄 تحب نحكي شوية، ولا أغيّرلك المود باقتراحات على ذوقك؟"
    if re.search(r"(?:^|\s)(?:شكرا|متشكر|تسلم|تسلمي|ثانكس|thanks|thank you)(?:\s|$)", t):
        return "حبيبي، تحت أمرك في أي وقت ❤️"
    if re.search(r"(?:^|\s)(?:انت مين|بتعمل ايه|تساعدني ازاي|بتعرف تعمل ايه)(?:\s|$)", t):
        return "أنا TIX، صاحبك في التسوّق 😄 قولّي محتاج إيه وميزانيتك كام، وأنا أدوّرلك في منتجات المتجر الفعلية من غير كلام من عندي."
    if re.fullmatch(r"(?:تمام|ماشي|اوكي|ok|okay|حلو|فل|اشطا|تسلم يا معلم)", t):
        return "تمام يا باشا 😄 لو محتاج أي حاجة أنا معاك."
    return None
