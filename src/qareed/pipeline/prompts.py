"""Prompts. Arabic instructions work for small local models and for large API models alike."""
from __future__ import annotations

from ..engine import BY_KEY, EXAMPLES, LETTER_NAMES, Request
from ..engine.footwords import word_grammar
from ..engine.scan import PoemScan, describe_errors, scan_poem, split_verse
from ..engine.units import foot_text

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


# Grammars (GBNF) for llama.cpp. They make the local model's answer follow the format exactly: hemistichs of
# vocalized Arabic words separated by " | ", one verse per line, the right number of lines, and nothing else.
# Other providers ignore them, and the parser still accepts looser answers from those.
# The rule for a word leaves out the names of the feet, so a model can't write فَعُولُنْ مَفَاعِيلُنْ and call it a verse.
_WORDS = '\nhemi ::= aword (" " aword){1,8}\n' + word_grammar()

NO_FEET = ("التفعيلات ميزان تقيس به فقط. لا تكتب «فعولن» ولا «مفاعيلن» ولا أي تفعيلة داخل القصيدة: "
           "البيت الذي فيه تفعيلة يُرفض كله. كل كلمة في الشطرين كلمة عربية لها معنى.")


SELF_CHECK = ("قبل أن تكتب الجواب قطّع كل شطر في تفكيرك حرفًا حرفًا: اكتب متحركاته وسواكنه، وقارنها بتفعيلات البحر، "
              "وغيّر الكلمات حتى تطابقها كلها. لا تكتب التقطيع في الجواب.")


def worked_example(key: str) -> str:
    """A classical half-verse cut into its feet, to show that words fill the feet rather than name them."""
    if key not in EXAMPLES:
        return ""
    s = scan_poem([split_verse(EXAMPLES[key])], meter=key)
    h = s.verses[0].hemis[0]
    if h.cost:
        return ""
    return "مثال على التقطيع: " + "، ".join(f"«{foot_text(h.text, h.units, f.units)}» وزنها {f.name}" for f in h.feet) + "."


def grammar_poem(count: int, meter_line: bool = False) -> str:
    head = '"العنوان: " aword (" " aword){0,5} "\\n"' + (' "البحر: " aword (" " aword){0,2} "\\n"' if meter_line else "")
    return f'root ::= {head} verse{{{count}}}\nverse ::= hemi " | " hemi "\\n"' + _WORDS


def grammar_verses(count: int) -> str:
    return f'root ::= verse{{{count}}}\nverse ::= hemi " | " hemi "\\n"' + _WORDS


def poem_request(q: Request, count: int, style: str = "classic") -> str:
    """One plain sentence, for a poetry model that takes a request rather than instructions (Fanar-Diwan)."""
    parts = [f"اكتب قصيدة {'حديثة اللغة' if style == 'modern' else 'فصيحة'} من {count} أبيات عن {q.topic or q.raw}"]
    if q.meter:
        parts.append(f"على البحر {BY_KEY[q.meter].ar}" + (f" ({q.form})" if q.form else ""))
    if q.rawi:
        parts.append(f"وقافيتها حرف {LETTER_NAMES.get(q.rawi, q.rawi)}")
    return " ".join(parts) + "، مع التشكيل الكامل."


def continue_poem(draft: str, so_far: list[str], missing: int) -> str:
    """The draft instructions again, for the verses still missing from a poem."""
    return (draft + "\n\nكُتب من هذه القصيدة حتى الآن:\n" + "\n".join(so_far)
            + f"\n\nاكتب {missing} من الأبيات الجديدة فقط لتكملة القصيدة، على البحر نفسه والقافية نفسها، ولا تكرر ما سبق.")


def grammar_verse() -> str:
    return 'root ::= hemi " | " hemi' + _WORDS


def _latin(text: str) -> bool:
    return any("a" <= c.lower() <= "z" for c in text)


def draft(q: Request, count: int, example: bool = True, style: str = "classic") -> str:
    n = str(count).translate(AR_DIGITS)
    rhyme = (f"القافية: الرويّ {LETTER_NAMES.get(q.rawi, q.rawi)} ({q.rawi})، بالحركة نفسها في آخر كل عجز." if q.rawi
             else "القافية: اختر رويًّا واحدًا يناسب الموضوع، والتزمه هو وحركته في آخر كل عجز.")
    lines = [f"اكتب قصيدة عمودية أصيلة من {n} أبيات بالضبط.", f"الطلب: {q.raw}"]
    if q.topic:
        lines.append(f"الموضوع: {q.topic}")
    if _latin(q.raw):
        lines.append("الطلب مكتوب بالإنجليزية، لكن القصيدة تُكتب بالعربية الفصحى.")
    lines.append("الأسلوب: " + ("لغة حديثة واضحة في الشكل العمودي." if style == "modern" else "لغة جزلة على طريقة القدماء."))
    if q.meter:
        lines += ["", "الوزن: يجب أن يستقيم كل شطر على ما يلي:", meter_spec(q.meter, q.form)]
        if example and q.meter in EXAMPLES:
            lines.append(f"بيت قديم على هذا البحر لتلتقط إيقاعه (لا تنقل كلماته): {EXAMPLES[q.meter]}")
            lines.append(worked_example(q.meter))
        lines.append(NO_FEET)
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
    lines.append(f"ثم {n} أسطر، في كل سطر بيت كامل: كلمات الشطر الأول، ثم العلامة | ، ثم كلمات الشطر الثاني.")
    return "\n".join(l for i, l in enumerate(lines) if l or (i and lines[i - 1]))


# Short instructions for small local models. A 2B model copies whatever it sees: given the list of feet
# (فَعُولُنْ مَفَاعِيلُنْ) or a format line such as «الصدر | العجز», it writes those instead of a poem.
# So these name the meter but show no feet, no template and no example; the grammar enforces the format.
def draft_small(q: Request, count: int, example: bool = False, style: str = "classic") -> str:
    n = str(count).translate(AR_DIGITS)
    lines = [f"اكتب قصيدة عربية فصيحة من {n} أبيات.", f"الطلب: {q.raw}"]
    if q.topic:
        lines.append(f"الموضوع: {q.topic}")
    if _latin(q.raw):
        lines.append("الطلب مكتوب بالإنجليزية، لكن القصيدة تُكتب بالعربية الفصحى.")
    if q.meter:
        m = BY_KEY[q.meter]
        lines.append(f"الوزن: {m.ar}" + (f" ({q.form})" if q.form else "") + ".")
        if example and q.meter in EXAMPLES:
            lines.append(f"بيت قديم على هذا البحر لتلتقط إيقاعه، لا تنقل كلماته: {EXAMPLES[q.meter]}")
    lines.append((f"القافية: اجعل آخر كل بيت ينتهي بحرف {LETTER_NAMES.get(q.rawi, q.rawi)}." if q.rawi
                  else "القافية: اجعل الأبيات كلها تنتهي بالحرف نفسه."))
    lines += ["الأسلوب: " + ("لغة حديثة واضحة." if style == "modern" else "لغة جزلة على طريقة القدماء."),
              "اكتب كلمات تعبّر عن الموضوع بصور محسوسة، واشكل كل حرف شكلًا تامًّا.",
              "في السطر الأول اكتب عنوانًا قصيرًا، ثم بيتًا واحدًا في كل سطر."]
    return "\n".join(lines)


def repair_small(q: Request, verse: list[str], scan: PoemScan, i: int) -> str:
    lines = [f"هذا بيت من قصيدة على {BY_KEY[q.meter].ar}" + (f" عن {q.topic}" if q.topic else "") + "، ووزنه مكسور:",
             f"{verse[0]} | {verse[1]}"]
    if scan.rhyme:
        lines.append(f"قافية القصيدة حرف {scan.rhyme.rawi_name}.")
    lines.append("أعد كتابة البيت بكلمات أخرى قريبة المعنى، وأبقِ القافية في آخره، واشكل كل حرف شكلًا تامًّا.")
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
    lines += [NO_FEET, "حافظ على المعنى والقافية، وغيّر الكلمات لا الحركات، واشكل كل حرف.",
              "اكتب البيت المصحّح وحده في سطر واحد: كلمات الشطر الأول، ثم العلامة | ، ثم كلمات الشطر الثاني."]
    return "\n".join(lines)


def repair_all(q: Request, verses: list[list[str]], scan: PoemScan, broken: list[int]) -> str:
    """Every broken verse of a round in one request, for models with few requests to spend."""
    lines = [f"في القصيدة التالية أبيات مكسورة الوزن أو القافية. أصلحها لتستقيم على {BY_KEY[q.meter].ar}.", meter_spec(q.meter, q.form)]
    if scan.rhyme:
        lines.append(f"قافية القصيدة: الرويّ {scan.rhyme.rawi_name} {scan.rhyme.vowel_name}.")
    lines += ["", "القصيدة كاملة:"] + [f"{i + 1}) {a} | {b}" for i, (a, b) in enumerate(verses)]
    lines += ["", "الأبيات المطلوب إصلاحها، وما وجده المدقّق فيها (/ متحرك، ٥ ساكن):"]
    for i in broken:
        faults = describe_errors(scan.verses[i]) + (list(scan.rhyme.per[i]) if scan.rhyme and scan.rhyme.per[i] else [])
        lines.append(f"البيت {i + 1}: " + "؛ ".join(faults))
    lines += ["", NO_FEET, SELF_CHECK, "حافظ على معنى كل بيت وعلى القافية، وغيّر الكلمات لا الحركات، واشكل كل حرف.",
              f"اكتب الأبيات المصحّحة وحدها ({len(broken)})، كل بيت في سطر يبدأ برقمه في القصيدة ثم قوس: "
              "رقم البيت) كلمات الشطر الأول | كلمات الشطر الثاني"]
    return "\n".join(lines)


def vocalize(plain_lines: list[str]) -> str:
    return ("اشكل الأبيات التالية شكلًا تامًّا صحيحًا كما يقرؤها نحويٌّ متأنٍّ، دون أن تغيّر أي حرف أو كلمة، "
            "وأبقِ « | » بين الشطرين. أعد الأسطر نفسها بالترتيب نفسه، دون أي شرح.\n\n" + "\n".join(plain_lines))


def critic(request: str, verses: list[list[str]]) -> str:
    poem = "\n".join(f"{i + 1}: {a} | {b}" for i, (a, b) in enumerate(verses))
    return ("أنت ناقد صارم للشعر العربي. قيّم القصيدة التالية بالنسبة إلى الطلب. 5 تعني مستوى شاعر متمكّن منشور.\n"
            f"الطلب: {request}\n\nالقصيدة:\n{poem}\n\n"
            'أعد كائن JSON واحدًا فقط بهذه المفاتيح: "topic" و"imagery" و"coherence" و"language" و"originality" '
            '(أعداد صحيحة من 1 إلى 5)، و"errors" (قائمة من 5 ملاحظات قصيرة على الأكثر بالإنجليزية عن أخطاء النحو أو الشكل '
            'أو اختيار الألفاظ، تبدأ كل منها برقم البيت، وتضع الكلمة العربية المقصودة بين قوسين)، '
            'و"comment" (جملتان بالإنجليزية).')
