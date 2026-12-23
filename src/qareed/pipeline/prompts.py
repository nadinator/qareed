"""Prompts. Arabic instructions work for small local models and for large API models alike."""
from __future__ import annotations

from ..engine import BY_KEY, EXAMPLES, LETTER_NAMES, Request
from ..engine.scan import PoemScan, describe_errors

SYSTEM = ("أنت شاعر عربي متمكّن من العروض الخليلي. تكتب بالعربية الفصحى المشكولة شكلًا تامًّا، "
          "وتلتزم بالصيغة المطلوبة حرفيًّا دون شرح.")
AR_DIGITS = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def meter_spec(key: str, form: str | None = None) -> str:
    m = BY_KEY[key]
    f = next((x for x in m.forms if x.name == form), m.forms[0])
    slots = lambda h: "\n".join(f"  {i + 1}) " + " أو ".join(f"{nm} [{p}]" for p, nm in slot) for i, slot in enumerate(h))
    return "\n".join([f"البحر: {m.ar}{'' if f.name == 'تام' else ' (' + f.name + ')'}",
                      f"تفعيلات الشطر: {f.feet}", f"مفتاح البحر لصفي الدين الحلي: {m.miftah}",
                      "الصدر، الصيغ المسموح بها في كل موضع (1 = حرف متحرك، 0 = حرف ساكن):", slots(f.h1),
                      "العجز:", slots(f.h2)])


def draft(q: Request, count: int, example: bool = True, style: str = "classic") -> str:
    n = str(count).translate(AR_DIGITS)
    rhyme = (f"القافية: الرويّ {LETTER_NAMES.get(q.rawi, q.rawi)} ({q.rawi})، بالحركة نفسها في آخر كل عجز." if q.rawi
             else "القافية: اختر رويًّا واحدًا يناسب الموضوع، والتزمه هو وحركته في آخر كل عجز.")
    lines = [f"اكتب قصيدة عمودية أصيلة من {n} أبيات بالضبط.", f"الطلب: {q.raw}"]
    if q.topic:
        lines.append(f"الموضوع: {q.topic}")
    lines.append("الأسلوب: " + ("لغة حديثة واضحة في الشكل العمودي." if style == "modern" else "لغة جزلة على طريقة القدماء."))
    if q.meter:
        lines += ["", "الوزن: يجب أن يستقيم كل شطر على ما يلي:", meter_spec(q.meter, q.form)]
        if example and q.meter in EXAMPLES:
            lines.append(f"بيت قديم على هذا البحر لتلتقط إيقاعه (لا تنقل كلماته): {EXAMPLES[q.meter]}")
    else:
        lines += ["", "الوزن: اختر بحرًا خليليًّا يناسب الموضوع، واذكره في سطر «البحر:»، والتزمه في كل شطر."]
    lines += ["", rhyme + " اجعل البيت الأول مصرَّعًا، ولا تكرّر كلمة القافية.", "", "القواعد:",
              "- اشكل كل حرف شكلًا تامًّا: الحركات والسكون والشدة والتنوين وعلامات الإعراب الصحيحة. "
              "اكتب همزة القطع (أ إ) واترك همزة الوصل ألفًا (ا).",
              "- يفحص مدقّق عروضي آلي كل شطر حرفًا حرفًا، فلا تُقِم الوزن بحركات خاطئة.",
              "- فكرة واحدة متماسكة وصور محسوسة، بلا حشو.", "- لا تقتبس أبياتًا مشهورة.", "",
              "اكتب بهذه الصيغة وحدها دون أي شرح:", "العنوان: <عنوان قصير>"]
    if not q.meter:
        lines.append("البحر: <اسم البحر>")
    lines += ["الصدر | العجز", f"(بيت في كل سطر، {n} أسطر)"]
    return "\n".join(lines)


def repair(q: Request, verse: list[str], scan: PoemScan, i: int) -> str:
    v = scan.verses[i]
    lines = [f"أصلح هذا البيت ليستقيم وزنه على {BY_KEY[q.meter].ar}.", meter_spec(q.meter, q.form)]
    if scan.rhyme:
        lines.append(f"قافية القصيدة: الرويّ {scan.rhyme.rawi_name} {scan.rhyme.vowel_name}.")
    lines.append(f"البيت: {verse[0]} | {verse[1]}")
    errs = describe_errors(v)
    if errs:
        lines.append("الأخطاء التي وجدها المدقّق (/ متحرك، ٥ ساكن):\n" + "\n".join(errs))
    if scan.rhyme and scan.rhyme.per[i]:
        lines.append("مشكلة القافية: " + "، ".join(scan.rhyme.per[i]))
    lines += ["حافظ على المعنى والقافية، وغيّر الكلمات لا الحركات، واشكل كل حرف.",
              "اكتب البيت المصحّح وحده في سطر واحد بالصيغة: الصدر | العجز"]
    return "\n".join(lines)


def vocalize(plain_lines: list[str]) -> str:
    return ("اشكل الأبيات التالية شكلًا تامًّا صحيحًا كما يقرؤها نحويٌّ متأنٍّ، دون أن تغيّر أي حرف أو كلمة، "
            "وأبقِ « | » بين الشطرين. أعد الأسطر نفسها بالترتيب نفسه، دون أي شرح.\n\n" + "\n".join(plain_lines))


def critic(request: str, verses: list[list[str]]) -> str:
    poem = "\n".join(f"{i + 1}: {a} | {b}" for i, (a, b) in enumerate(verses))
    return ("أنت ناقد صارم للشعر العربي. قيّم القصيدة التالية بالنسبة إلى الطلب. 5 تعني مستوى شاعر متمكّن منشور.\n"
            f"الطلب: {request}\n\nالقصيدة:\n{poem}\n\n"
            'أعد كائن JSON واحدًا فقط بهذه المفاتيح: "topic" و"imagery" و"coherence" و"language" و"originality" '
            '(أعداد صحيحة من 1 إلى 5)، و"errors" (قائمة من 5 ملاحظات قصيرة على الأكثر بالعربية عن أخطاء النحو أو الشكل '
            'أو اختيار الألفاظ، تبدأ كل منها برقم البيت)، و"comment" (جملتان بالعربية).')
